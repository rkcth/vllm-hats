# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guard 2: CommonMark §4.5 code-fence & `<tool_call>` OUTPUT steering suspension.

Exact 1-to-1 port of Radiance Omni `CastFenceVocab` & `CastFenceState`
(`core/sched/batch.h`, commit `57e93e0a`):
- Pre-scans model vocabulary once into `CastFenceVocab` (fast path skips >95% of tokens).
- Tracks CommonMark §4.5 backtick/tilde code fences with opener blockquote depth &
  indent column matching, info-string backtick cancellation (` ```foo``` `), unlimited
  trailing whitespace on closing lines, container/list prefixes (`- `, `* `, `+ `,
  `1. `, `12) `, `> `), lone CR / CRLF coalescing, single-line inline backtick spans,
  and empty-piece control tokens.
- Tracks `<tool_call>...</tool_call>` both via isolated single-token special IDs
  (e.g. Qwen) and multi-token / BPE-glued byte-stream matching, strictly isolated
  from markdown fence state while inside `<tool_call>`.
- Supports assistant-prefill `cast_continued_text` seeding and stateless `clone()` for
  replayed / speculative draft tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


K_HAS_NEWLINE = 0x01    # piece contains '\n' or '\r'
K_HAS_FENCE_CHAR = 0x02  # piece contains '`' or '~'
K_LINE_PREFIX = 0x04    # pure ws / blockquote '>' / short list marker
K_TOOL_OPEN = 0x08      # single-token <tool_call> marker
K_TOOL_CLOSE = 0x10     # single-token </tool_call> marker
K_EMPTY = 0x20          # empty piece (e.g., control / unknown token)
K_HAS_TOOL_TEXT = 0x40  # piece may overlap text <tool_call> / </tool_call>
K_ALWAYS_SCAN = K_HAS_NEWLINE | K_HAS_FENCE_CHAR | K_HAS_TOOL_TEXT
K_STORE_PIECE = K_ALWAYS_SCAN | K_LINE_PREFIX

_TOOL_OPEN_TAG = "<tool_call>"
_TOOL_CLOSE_TAG = "</tool_call>"
_TOOL_TAILS = ("tool_call>", "/tool_call>")
_TOOL_START_CHARS = frozenset("/tol_ca>")


def is_line_prefix(s: str) -> bool:
    """Return True if `s` is pure whitespace/`>` or a short markdown list marker prefix."""
    if not s:
        return False
    if all(c in (" ", "\t", ">") for c in s):
        return True
    i = 0
    n = len(s)
    while i < n and s[i] in (" ", "\t", ">"):
        i += 1
    if i >= n:
        return True
    c = s[i]
    if c in ("-", "*", "+", ".", ")"):
        i += 1
    elif "0" <= c <= "9":
        nd = 0
        while i < n and "0" <= s[i] <= "9" and nd < 3:
            i += 1
            nd += 1
        if i < n and s[i] in (".", ")"):
            i += 1
    else:
        return False
    while i < n and s[i] in (" ", "\t"):
        i += 1
    return i == n


def may_overlap_tool_tag(s: str) -> bool:
    """Return True if decoded token piece `s` can begin or continue `<tool_call>` / `</tool_call>`."""
    if not s:
        return False
    if "<" in s:
        return True
    if s[0] not in _TOOL_START_CHARS:
        return False
    for tail in _TOOL_TAILS:
        tlen = len(tail)
        for off in range(tlen):
            suf = tail[off:]
            if len(s) <= len(suf):
                if suf.startswith(s):
                    return True
            else:
                if s.startswith(suf):
                    return True
    return False


class CastFenceVocab:
    """Pre-scanned vocabulary table for Guard 2 (built once at model load, shared read-only)."""

    __slots__ = (
        "flags",
        "pieces",
        "match_tool_open_text",
        "match_tool_close_text",
    )

    def __init__(
        self,
        flags: bytearray,
        pieces: dict[int, str],
        *,
        match_tool_open_text: bool = False,
        match_tool_close_text: bool = False,
    ) -> None:
        self.flags = flags
        self.pieces = pieces
        self.match_tool_open_text = match_tool_open_text
        self.match_tool_close_text = match_tool_close_text

    @classmethod
    def build(
        cls,
        n_vocab: int,
        piece_fn: Callable[[int], str],
        open_seq: Sequence[int] = (),
        close_seq: Sequence[int] = (),
    ) -> "CastFenceVocab":
        """Pre-scan `[0, n_vocab)` using `piece_fn(token_id) -> str`."""
        if n_vocab <= 0:
            return cls(bytearray(), {})
        flags = bytearray(n_vocab)
        pieces: dict[int, str] = {}

        single_open = int(open_seq[0]) if len(open_seq) == 1 else -1
        single_close = int(close_seq[0]) if len(close_seq) == 1 else -1
        match_open_text = single_open < 0
        match_close_text = single_close < 0
        need_tool_text = match_open_text or match_close_text

        for tid in range(n_vocab):
            fl = 0
            if tid == single_open:
                fl |= K_TOOL_OPEN
            if tid == single_close:
                fl |= K_TOOL_CLOSE
            s = piece_fn(tid)
            if not s:
                fl |= K_EMPTY
            else:
                has_nl = ("\n" in s) or ("\r" in s)
                has_fc = ("`" in s) or ("~" in s)
                if has_nl:
                    fl |= K_HAS_NEWLINE
                if has_fc:
                    fl |= K_HAS_FENCE_CHAR
                if need_tool_text and may_overlap_tool_tag(s):
                    fl |= K_HAS_TOOL_TEXT
                if (not has_nl) and (not has_fc) and is_line_prefix(s):
                    fl |= K_LINE_PREFIX
                if fl & K_STORE_PIECE:
                    pieces[tid] = s
            flags[tid] = fl

        return cls(
            flags,
            pieces,
            match_tool_open_text=match_open_text,
            match_tool_close_text=match_close_text,
        )

    def piece(self, token_id: int) -> str:
        return self.pieces.get(token_id, "")

    @property
    def n_vocab(self) -> int:
        return len(self.flags)


def cast_build_fence_vocab(tokenizer: Any) -> CastFenceVocab | None:
    """Build a `CastFenceVocab` from a HuggingFace / vLLM tokenizer (best-effort)."""
    if tokenizer is None:
        return None
    n_vocab = 0
    if hasattr(tokenizer, "vocab_size"):
        try:
            n_vocab = int(tokenizer.vocab_size)
        except Exception:
            n_vocab = 0
    if hasattr(tokenizer, "__len__"):
        try:
            n_vocab = max(n_vocab, int(len(tokenizer)))
        except Exception:
            pass
    if n_vocab <= 0:
        return None

    def _probe_single_tag(tag: str) -> tuple[int, ...]:
        if hasattr(tokenizer, "encode"):
            try:
                ids = tokenizer.encode(tag, add_special_tokens=False)
                if isinstance(ids, (list, tuple)) and len(ids) == 1 and int(ids[0]) >= 0:
                    return (int(ids[0]),)
            except TypeError:
                try:
                    ids = tokenizer.encode(tag)
                    if isinstance(ids, (list, tuple)) and len(ids) == 1 and int(ids[0]) >= 0:
                        return (int(ids[0]),)
                except Exception:
                    pass
            except Exception:
                pass
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            try:
                tid = tokenizer.convert_tokens_to_ids(tag)
                if isinstance(tid, int) and 0 <= tid < n_vocab:
                    unk = getattr(tokenizer, "unk_token_id", None)
                    if unk is None or tid != unk:
                        return (int(tid),)
            except Exception:
                pass
        return ()

    open_seq = _probe_single_tag(_TOOL_OPEN_TAG)
    close_seq = _probe_single_tag(_TOOL_CLOSE_TAG)

    decode_fn = getattr(tokenizer, "decode", None)

    def _piece(tid: int) -> str:
        if decode_fn is not None:
            try:
                s = decode_fn([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                return str(s) if s is not None else ""
            except TypeError:
                try:
                    s = decode_fn([tid])
                    return str(s) if s is not None else ""
                except Exception:
                    return ""
            except Exception:
                return ""
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            try:
                tok = tokenizer.convert_ids_to_tokens(tid)
                return str(tok) if tok is not None else ""
            except Exception:
                return ""
        return ""

    return CastFenceVocab.build(n_vocab, _piece, open_seq=open_seq, close_seq=close_seq)


@dataclass
class CastFenceState:
    """Stateless-across-steps CommonMark §4.5 code-fence + `<tool_call>` automaton.

    1-to-1 port of Radiance Omni `CastFenceState` (`core/sched/batch.h`, `57e93e0a`).
    """

    in_code_fence: bool = False
    opening_line: bool = False
    opening_info_started: bool = False
    fence_char: str = ""          # '`' or '~' when in_code_fence
    open_fence_len: int = 0
    open_bq_depth: int = 0        # '>' blockquote depth of opening fence
    open_indent_col: int = 0      # column of opening fence's first fence char
    at_line_start: bool = True
    cur_bq_depth: int = 0         # '>' count on current line while at_line_start
    cur_indent_col: int = 0       # column on current line while at_line_start
    line_pfx_st: int = 0          # 0=ws/'>', 1=digits, 2=list delim needs ws, 3=list pfx ready
    line_digits: int = 0          # 0..3 digits in ordered list prefix
    line_fence_ch: str = ""       # '`' or '~' being accumulated at line start
    line_fence_run: int = 0
    closing_cand: bool = False
    closing_ws: bool = False
    inline_bt_len: int = 0        # >0 inside single-line inline `code` span
    inline_bt_run: int = 0        # contiguous mid-line '`' run
    prev_was_cr: bool = False     # coalesces '\r\n' into one line ending
    in_tool_xml: bool = False
    tool_open_pos: int = 0        # byte progress in "<tool_call>"
    tool_close_pos: int = 0       # byte progress in "</tool_call>"

    @property
    def suspended(self) -> bool:
        return self.in_code_fence or self.in_tool_xml

    def clone(self) -> "CastFenceState":
        return CastFenceState(
            in_code_fence=self.in_code_fence,
            opening_line=self.opening_line,
            opening_info_started=self.opening_info_started,
            fence_char=self.fence_char,
            open_fence_len=self.open_fence_len,
            open_bq_depth=self.open_bq_depth,
            open_indent_col=self.open_indent_col,
            at_line_start=self.at_line_start,
            cur_bq_depth=self.cur_bq_depth,
            cur_indent_col=self.cur_indent_col,
            line_pfx_st=self.line_pfx_st,
            line_digits=self.line_digits,
            line_fence_ch=self.line_fence_ch,
            line_fence_run=self.line_fence_run,
            closing_cand=self.closing_cand,
            closing_ws=self.closing_ws,
            inline_bt_len=self.inline_bt_len,
            inline_bt_run=self.inline_bt_run,
            prev_was_cr=self.prev_was_cr,
            in_tool_xml=self.in_tool_xml,
            tool_open_pos=self.tool_open_pos,
            tool_close_pos=self.tool_close_pos,
        )

    @staticmethod
    def advance_col(col: int, ch: str) -> int:
        return (col + (4 - (col & 3))) if ch == "\t" else (col + 1)

    def on_newline(self) -> None:
        if self.in_code_fence and (not self.opening_line) and self.closing_cand:
            self.in_code_fence = False
            self.fence_char = ""
            self.open_fence_len = 0
            self.open_bq_depth = 0
            self.open_indent_col = 0
        self.opening_line = False
        self.opening_info_started = False
        self.at_line_start = True
        self.cur_bq_depth = 0
        self.cur_indent_col = 0
        self.line_pfx_st = 0
        self.line_digits = 0
        self.line_fence_ch = ""
        self.line_fence_run = 0
        self.closing_cand = False
        self.closing_ws = False
        self.inline_bt_len = 0
        self.inline_bt_run = 0
        self.tool_open_pos = 0

    def reset_after_tool_close(self) -> None:
        self.in_tool_xml = False
        self.tool_open_pos = 0
        self.tool_close_pos = 0
        self.at_line_start = False
        self.cur_bq_depth = 0
        self.cur_indent_col = 0
        self.line_pfx_st = 0
        self.line_digits = 0
        self.line_fence_ch = ""
        self.line_fence_run = 0
        self.closing_cand = False
        self.closing_ws = False
        self.inline_bt_len = 0
        self.inline_bt_run = 0
        self.prev_was_cr = False

    def feed_char(
        self,
        ch: str,
        match_open_text: bool = False,
        match_close_text: bool = False,
    ) -> None:
        if self.in_tool_xml:
            # Strictly isolated from markdown fence state while inside <tool_call>...</tool_call>.
            if match_close_text:
                if ch == _TOOL_CLOSE_TAG[self.tool_close_pos]:
                    self.tool_close_pos += 1
                    if self.tool_close_pos == len(_TOOL_CLOSE_TAG):
                        self.reset_after_tool_close()
                else:
                    self.tool_close_pos = 1 if ch == "<" else 0
            return

        if ch == "\n":
            if self.prev_was_cr:
                self.prev_was_cr = False
                return
            self.on_newline()
            return
        if ch == "\r":
            self.prev_was_cr = True
            self.on_newline()
            return
        self.prev_was_cr = False

        if not self.in_code_fence:
            if self.at_line_start:
                if self.line_fence_run == 0:
                    if self.line_pfx_st == 0:
                        if ch in (" ", "\t"):
                            self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
                            return
                        if ch == ">":
                            self.cur_bq_depth += 1
                            self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
                            return
                        if ch in ("`", "~"):
                            self.line_fence_ch = ch
                            self.line_fence_run = 1
                            return
                        if ch in ("-", "*", "+"):
                            self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
                            self.line_pfx_st = 2
                            return
                        if "0" <= ch <= "9":
                            self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
                            self.line_pfx_st = 1
                            self.line_digits = 1
                            return
                        self.at_line_start = False
                    elif self.line_pfx_st == 1:
                        if "0" <= ch <= "9" and self.line_digits < 3:
                            self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
                            self.line_digits += 1
                            return
                        if ch in (".", ")"):
                            self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
                            self.line_pfx_st = 2
                            return
                        self.at_line_start = False
                    elif self.line_pfx_st == 2:
                        if ch in (" ", "\t"):
                            self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
                            self.line_pfx_st = 3
                            return
                        self.at_line_start = False
                    else:  # line_pfx_st == 3: after list marker + space
                        if ch in (" ", "\t"):
                            self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
                            return
                        if ch in ("`", "~"):
                            self.line_fence_ch = ch
                            self.line_fence_run = 1
                            return
                        self.at_line_start = False
                    self.line_pfx_st = 0
                    self.line_digits = 0
                else:
                    if ch == self.line_fence_ch:
                        self.line_fence_run += 1
                        if self.line_fence_run >= 3:
                            self.in_code_fence = True
                            self.fence_char = self.line_fence_ch
                            self.open_fence_len = self.line_fence_run
                            self.open_bq_depth = self.cur_bq_depth
                            self.open_indent_col = self.cur_indent_col
                            self.opening_line = True
                            self.opening_info_started = False
                            self.at_line_start = False
                            self.line_pfx_st = 0
                            self.line_digits = 0
                            self.inline_bt_len = 0
                            self.inline_bt_run = 0
                            self.tool_open_pos = 0
                        return
                    # 1..2 backticks at line start followed by non-backtick -> inline code span.
                    if self.line_fence_ch == "`":
                        self.inline_bt_len = self.line_fence_run
                    self.at_line_start = False
                    self.line_pfx_st = 0
                    self.line_digits = 0
                    self.line_fence_ch = ""
                    self.line_fence_run = 0

            # Mid-line prose: track single-line inline backtick spans & optional text <tool_call>.
            if ch == "`":
                self.inline_bt_run += 1
                self.tool_open_pos = 0
                return
            if self.inline_bt_run > 0:
                if self.inline_bt_len == 0:
                    self.inline_bt_len = self.inline_bt_run
                elif self.inline_bt_run == self.inline_bt_len:
                    self.inline_bt_len = 0
                self.inline_bt_run = 0
            if match_open_text and self.inline_bt_len == 0:
                if ch == _TOOL_OPEN_TAG[self.tool_open_pos]:
                    self.tool_open_pos += 1
                    if self.tool_open_pos == len(_TOOL_OPEN_TAG):
                        self.in_tool_xml = True
                        self.tool_open_pos = 0
                        self.tool_close_pos = 0
                else:
                    self.tool_open_pos = 1 if ch == "<" else 0
            return

        # Inside an open code fence
        if self.opening_line:
            if ch == self.fence_char and not self.opening_info_started:
                self.open_fence_len += 1
            elif self.fence_char == "`" and ch == "`" and self.opening_info_started:
                # CommonMark §4.5: backticks are forbidden in the info string of a backtick
                # code fence (e.g. "```foo``` is inline code"), so cancel the fence cleanly.
                prev_bt = self.open_fence_len
                self.in_code_fence = False
                self.fence_char = ""
                self.opening_line = False
                self.opening_info_started = False
                self.open_fence_len = 0
                self.open_bq_depth = 0
                self.open_indent_col = 0
                self.at_line_start = False
                self.line_pfx_st = 0
                self.line_digits = 0
                self.line_fence_ch = ""
                self.line_fence_run = 0
                self.closing_cand = False
                self.closing_ws = False
                self.inline_bt_len = prev_bt
                self.inline_bt_run = 1
            else:
                self.opening_info_started = True
            return

        if self.at_line_start:
            if self.line_fence_run == 0 and ch in (" ", "\t"):
                self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
            elif self.line_fence_run == 0 and ch == ">":
                self.cur_bq_depth += 1
                self.cur_indent_col = self.advance_col(self.cur_indent_col, ch)
            elif ch == self.fence_char and not self.closing_cand:
                # CommonMark §4.5 container-depth & indent rule: a closing fence must match
                # the opener's '>' blockquote depth and be indented <= open_indent_col + 3.
                if self.line_fence_run == 0 and (
                    self.cur_bq_depth != self.open_bq_depth
                    or self.cur_indent_col > self.open_indent_col + 3
                ):
                    self.at_line_start = False
                    self.closing_cand = False
                    self.closing_ws = False
                    self.line_fence_run = 0
                else:
                    self.line_fence_run += 1
                    if self.line_fence_run >= self.open_fence_len:
                        self.closing_cand = True
            elif ch == self.fence_char and self.closing_cand and not self.closing_ws:
                self.line_fence_run += 1
            elif self.closing_cand and ch in (" ", "\t"):
                self.closing_ws = True
            else:
                self.at_line_start = False
                self.closing_cand = False
                self.closing_ws = False
                self.line_fence_run = 0

    def feed_text(
        self,
        text: str,
        match_open_text: bool = True,
        match_close_text: bool = True,
    ) -> None:
        for ch in text:
            self.feed_char(ch, match_open_text, match_close_text)

    def feed_token(self, tok: int, vocab: CastFenceVocab) -> None:
        if tok < 0 or tok >= len(vocab.flags):
            return
        fl = vocab.flags[tok]
        if fl & K_TOOL_OPEN:
            if (not self.in_code_fence) and (not self.in_tool_xml):
                # Settle any pending backtick run first so inline mentions like `` `<tool_call>` ``
                # on single-token-tool models (Qwen) never falsely latch in_tool_xml!
                self.prev_was_cr = False
                if self.at_line_start and self.line_fence_run > 0 and self.line_fence_ch == "`":
                    self.inline_bt_len = self.line_fence_run
                elif self.inline_bt_run > 0:
                    if self.inline_bt_len == 0:
                        self.inline_bt_len = self.inline_bt_run
                    elif self.inline_bt_run == self.inline_bt_len:
                        self.inline_bt_len = 0
                    self.inline_bt_run = 0
                self.at_line_start = False
                self.line_pfx_st = 0
                self.line_digits = 0
                self.line_fence_ch = ""
                self.line_fence_run = 0
                if self.inline_bt_len == 0:
                    self.in_tool_xml = True
                    self.tool_open_pos = 0
                    self.tool_close_pos = 0
            return
        if fl & K_TOOL_CLOSE:
            if self.in_tool_xml:
                self.reset_after_tool_close()
            return
        if fl & K_EMPTY:
            return

        need_scan = bool(fl & K_ALWAYS_SCAN) or (
            bool(fl & K_LINE_PREFIX)
            and (not self.in_tool_xml)
            and (self.at_line_start or self.closing_cand)
        )
        if need_scan:
            sv = vocab.piece(tok)
            for ch in sv:
                self.feed_char(ch, vocab.match_tool_open_text, vocab.match_tool_close_text)
        elif self.in_tool_xml:
            self.tool_close_pos = 0
        else:
            # Fast path (>95% of vocab): non-empty token with no newline, no backtick/tilde,
            # no tool-tag overlap, and (if K_LINE_PREFIX) neither at_line_start nor closing_cand.
            self.prev_was_cr = False
            self.tool_open_pos = 0
            if self.in_code_fence and self.opening_line:
                self.opening_info_started = True
            else:
                if not self.in_code_fence:
                    if self.at_line_start and self.line_fence_run > 0 and self.line_fence_ch == "`":
                        self.inline_bt_len = self.line_fence_run
                    elif self.inline_bt_run > 0:
                        if self.inline_bt_len == 0:
                            self.inline_bt_len = self.inline_bt_run
                        elif self.inline_bt_run == self.inline_bt_len:
                            self.inline_bt_len = 0
                        self.inline_bt_run = 0
                self.at_line_start = False
                self.line_pfx_st = 0
                self.line_digits = 0
                self.line_fence_ch = ""
                self.line_fence_run = 0
                self.closing_cand = False
                self.closing_ws = False
