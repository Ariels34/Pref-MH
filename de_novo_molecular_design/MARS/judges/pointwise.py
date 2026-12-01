import os
import re
import json
import random
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional
from urllib import request as urlrequest
from urllib import error as urlerror
from rdkit import Chem

from .prompts import pointwise_system_prompt, build_pointwise_prompt


log = logging.getLogger(__name__)

# "SCORE: 8", "score = 10", "Score: 7/10", optionally **bold**. Take the LAST
# match (handles a model that restates), require a standalone 1-10.
_SCORE_RE = re.compile(r'score\s*[:\-=]?\s*\**\s*(10|[1-9])\b', re.IGNORECASE)
_OUTOF_RE = re.compile(r'\b(10|[1-9])\s*(?:/|out\s+of)\s*10\b', re.IGNORECASE)
_NUM_RE = re.compile(r'(?:^|[^0-9.])(10|[1-9])(?:[^0-9.]|$)')


class LLMPointwiseScorer:
    '''
    Pointwise LLM scorer for the pointwise-MH baseline.

    Rates a SINGLE molecule 1-10 for follow-up promise (drug-likeness etc.),
    averaged over n_samples calls, and returns the score normalized to (0, 1]
    (raw/10). Used as s(x) in a standard MH acceptance ratio -- the LLM-scored
    analog of MARS's predictor score.

    @params:
        base_url, model, api_key : OpenAI-compatible endpoint
        temperature : sampling temperature (>0 to average diverse samples)
        cot         : reason before scoring; bumps max_tokens default
        max_tokens  : response cap (default 4096 with CoT, 8 without)
        n_samples   : LLM calls per molecule, averaged (reduces score noise)
        request_timeout, max_workers, retries : HTTP behavior
        fail_after_consecutive : abort (raise) after this many consecutive
                                 request failures; 0 disables. Prevents a
                                 silent outage from filling scores with the
                                 neutral fallback.
        seed        : RNG seed for the neutral-fallback coin and tie-breaks
    '''

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        temperature: float = 1.0,
        cot: bool = True,
        max_tokens: Optional[int] = None,
        n_samples: int = 1,
        request_timeout: float = 120.0,
        max_workers: int = 8,
        retries: int = 2,
        fail_after_consecutive: int = 32,
        seed: Optional[int] = None,
    ):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.api_key = api_key or os.environ.get('OPENAI_API_KEY') or 'EMPTY'
        self.temperature = temperature
        self.cot = cot
        self.max_tokens = (4096 if cot else 8) if max_tokens is None else max_tokens
        self.n_samples = max(1, int(n_samples))
        self.request_timeout = request_timeout
        self.max_workers = max_workers
        self.retries = retries
        self.fail_after_consecutive = fail_after_consecutive
        self.rng = random.Random(seed)
        self._consecutive_failures = 0
        self._failure_lock = __import__('threading').Lock()
        # neutral score used when a reply can't be parsed / the call fails
        self.neutral = 0.5
        # When True, _score_one appends per-call records (prompt + raw replies +
        # parsed ratings) to self.debug_records so an external inspector can show
        # the rater's reasoning. Off by default; no effect on scoring behavior.
        # Mirrors LLMJudge.debug_capture.
        self.debug_capture = False
        self.debug_records: List[dict] = []

    def _smiles(self, mol: Chem.Mol) -> str:
        try:
            return Chem.MolToSmiles(mol)
        except Exception:
            return ''

    def _post_chat(self, messages, n: int) -> List[str]:
        url = self.base_url + '/chat/completions'
        body = {'model': self.model, 'messages': messages,
                'temperature': self.temperature, 'max_tokens': self.max_tokens, 'n': n}
        data = json.dumps(body).encode('utf-8')
        headers = {'Content-Type': 'application/json',
                   'Authorization': f'Bearer {self.api_key}'}
        last_err = None
        for attempt in range(self.retries + 1):
            try:
                req = urlrequest.Request(url, data=data, headers=headers, method='POST')
                with urlrequest.urlopen(req, timeout=self.request_timeout) as resp:
                    payload = json.loads(resp.read().decode('utf-8'))
                with self._failure_lock:
                    self._consecutive_failures = 0
                return [c['message']['content'] for c in payload['choices']]
            except (urlerror.URLError, urlerror.HTTPError, TimeoutError,
                    json.JSONDecodeError, KeyError) as e:
                last_err = e
                log.warning('pointwise scorer call failed (attempt %d): %s', attempt + 1, e)
        log.error('pointwise scorer giving up after %d attempts; using neutral score. '
                  'Last error: %s', self.retries + 1, last_err)
        if self.fail_after_consecutive > 0:
            with self._failure_lock:
                self._consecutive_failures += 1
                streak = self._consecutive_failures
            if streak >= self.fail_after_consecutive:
                raise RuntimeError(
                    f'Pointwise scorer failed {streak} consecutive requests at '
                    f'{self.base_url}; aborting rather than scoring everything neutral. '
                    f'Last error: {last_err}')
        return []

    @staticmethod
    def _parse_score(text: str) -> Optional[int]:
        '''Extract an integer 1-10. Prefer "SCORE: N"; fall back to the last
        standalone 1-10 in the text. None if nothing parseable.'''
        if not text:
            return None
        t = text.strip()
        m = None
        for match in _SCORE_RE.finditer(t):
            m = match
        if m is not None:
            return int(m.group(1))
        # "N/10" or "N out of 10" (take the numerator, not the denominator)
        m = None
        for match in _OUTOF_RE.finditer(t):
            m = match
        if m is not None:
            return int(m.group(1))
        last = None
        for match in _NUM_RE.finditer(t):
            last = match.group(1)
        return int(last) if last is not None else None

    def _score_one(self, smiles: str) -> float:
        '''Average n_samples LLM ratings of one molecule, normalized to (0, 1].'''
        if not smiles:
            return self.neutral
        messages = [{'role': 'system', 'content': pointwise_system_prompt(self.cot)},
                    {'role': 'user', 'content': build_pointwise_prompt(smiles, cot=self.cot)}]
        replies = self._post_chat(messages, n=self.n_samples)
        vals = []
        for r in replies:
            s = self._parse_score(r)
            if s is not None:
                vals.append(s)
        # fill failures/unparseable with the neutral midpoint (5/10)
        parsed = list(vals)
        n_missing = self.n_samples - len(vals)
        vals.extend([5] * n_missing)
        raw = sum(vals) / len(vals)        # in [1, 10]
        if self.debug_capture:
            self.debug_records.append({
                'smiles': smiles,
                'system': messages[0]['content'],
                'user': messages[1]['content'],
                'replies': list(replies),
                'parsed': parsed,          # successfully parsed ratings only
                'n_unparsed': n_missing,   # filled with the neutral 5
                'raw_mean': raw,
            })
        return max(raw / 10.0, 1e-3)       # normalize to (0, 1], keep strictly > 0

    def score_batch(self, mols: List[Chem.Mol]) -> List[float]:
        smiles = [self._smiles(m) for m in mols]
        out: List[Optional[float]] = [None] * len(mols)
        if self.max_workers <= 1 or len(mols) <= 1:
            for i, s in enumerate(smiles):
                out[i] = self._score_one(s)
            return out  # type: ignore
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            fut_to_i = {ex.submit(self._score_one, s): i for i, s in enumerate(smiles)}
            for fut, i in fut_to_i.items():
                out[i] = fut.result()
        return out  # type: ignore
