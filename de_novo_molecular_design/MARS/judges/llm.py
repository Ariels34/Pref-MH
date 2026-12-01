import os
import re
import json
import random
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Optional
from urllib import request as urlrequest
from urllib import error as urlerror
from rdkit import Chem

from .base import Judge, PreferenceResult
from .prompts import build_user_prompt, system_prompt


log = logging.getLogger(__name__)


# Matches the structured CoT tail. Used first; if it fails we fall back to
# the LAST standalone A/B letter in the reply (not the first, since CoT text
# routinely mentions "molecule A" and "molecule B" while reasoning).
# Match the structured CoT tail. Accepts:
#   "Final answer: A"      "FINAL ANSWER - B"      "answer: A"      "ANSWER: B"
# i.e. either "answer" or "final answer", optionally followed by a colon/dash,
# optionally bolded with asterisks. Always take the LAST occurrence to handle
# models that restate themselves.
_FINAL_ANSWER_RE = re.compile(
    r'(?:final\s*answer|answer)\s*[:\-]?\s*\**\s*([AB])\b', re.IGNORECASE)
_BOXED_RE = re.compile(r'\\boxed\{\s*([AB])\s*\}', re.IGNORECASE)
_TAG_RE = re.compile(r'<answer>\s*([AB])\s*</answer>', re.IGNORECASE)
_STANDALONE_AB_RE = re.compile(r'(?:^|[^A-Za-z])([AB])(?:[^A-Za-z]|$)')


class LLMJudge(Judge):
    '''
    Pairwise judge backed by an OpenAI-compatible chat completions endpoint.

    Designed for local Qwen 235B served via vLLM/Ollama/SGLang, but works
    with any server that implements POST /v1/chat/completions and supports
    the `n` parameter for multiple samples per request.

    For each pair we draw N votes split across two prompt orderings
    (A=old/B=new and A=new/B=old) to cancel positional bias.

    @params:
        objective       : objective name; used for logging and for prompt
                          selection in 'separate' mode
        base_url        : OpenAI-compatible server, e.g. 'http://localhost:8000/v1'
        model           : model id served by the endpoint
        api_key         : optional bearer token (vLLM/Ollama usually accept anything)
        temperature     : sampling temperature; must be > 0 to get diverse votes
        max_tokens      : cap on response tokens. With cot=False the model only
                          needs 1-4 tokens. With cot=True it needs room to reason;
                          default is 3500 -- leaves comfortable headroom inside a
                          4096-token context window for the prompt, while still
                          fitting easily inside 8192 if the server is configured
                          with a bigger context.
        cot             : if True, ask the model to reason then answer; the parser
                          looks for "Final answer: A/B" (also accepts \\boxed{X} and
                          <answer>X</answer>), with a last-A/B fallback. If False,
                          the model is constrained to a single letter.
        mode            : 'separate' or 'joint'
        request_timeout : per-request HTTP timeout in seconds
        max_workers     : parallelism across pairs in a vote batch
        retries         : retries per request before falling back to a coin flip
        seed            : RNG seed for order randomization and tie-breaking
    '''

    def __init__(
        self,
        objective: str,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        cot: bool = True,
        mode: str = 'separate',
        request_timeout: float = 120.0,
        max_workers: int = 8,
        retries: int = 2,
        seed: Optional[int] = None,
        fail_after_consecutive: int = 32,
        prompt_variant: str = 'general',
    ):
        super().__init__(name=objective)
        self.objective = objective
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.api_key = api_key or os.environ.get('OPENAI_API_KEY') or 'EMPTY'
        self.temperature = temperature
        self.cot = cot
        # Reasoning needs room; bare-letter mode does not. 3500 leaves headroom
        # for the prompt inside a 4096 context (matches our default
        # MAX_MODEL_LEN in serve_vllm.sh) without forcing the user to bump it.
        if max_tokens is None:
            self.max_tokens = 3500 if cot else 4
        else:
            self.max_tokens = max_tokens
        self.mode = mode
        self.request_timeout = request_timeout
        self.max_workers = max_workers
        self.retries = retries
        self.rng = random.Random(seed)
        # When the upstream LLM goes down, the "coin flip" fallback silently
        # contaminates the chain (every step accepts/rejects on a 50/50 vote).
        # After this many consecutive request failures across the judge, raise
        # RuntimeError so the worker exits non-zero and the orchestrator
        # marks the run FAIL — far better than a silently invalid experiment.
        # 0 disables the safety net.
        self.fail_after_consecutive = fail_after_consecutive
        self._consecutive_failures = 0
        self._failure_lock = __import__('threading').Lock()
        # 'general' or 'alzheimer'; only meaningful when mode == 'joint'.
        self.prompt_variant = prompt_variant
        # When True, _vote_one_direction appends per-call records
        # (prompt + raw replies + parsed choices) to self.debug_records so an
        # external inspector can show the judge's reasoning. Off by default;
        # has no effect on voting behavior.
        self.debug_capture = False
        self.debug_records: list = []

    def _smiles(self, mol: Chem.Mol) -> str:
        try:
            return Chem.MolToSmiles(mol)
        except Exception:
            return ''

    def _post_chat(self, messages, n: int) -> List[str]:
        '''POST one chat completions call requesting n samples. Returns list of content strings.'''
        url = self.base_url + '/chat/completions'
        body = {
            'model': self.model,
            'messages': messages,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'n': n,
        }
        data = json.dumps(body).encode('utf-8')
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}',
        }
        last_err = None
        for attempt in range(self.retries + 1):
            try:
                req = urlrequest.Request(url, data=data, headers=headers, method='POST')
                with urlrequest.urlopen(req, timeout=self.request_timeout) as resp:
                    payload = json.loads(resp.read().decode('utf-8'))
                with self._failure_lock:
                    self._consecutive_failures = 0
                return [c['message']['content'] for c in payload['choices']]
            except (urlerror.URLError, urlerror.HTTPError, TimeoutError, json.JSONDecodeError, KeyError) as e:
                last_err = e
                log.warning('LLM judge call failed (attempt %d): %s', attempt + 1, e)
        log.error('LLM judge giving up after %d attempts; falling back to coin flip. Last error: %s',
                  self.retries + 1, last_err)
        # Sustained outage detection: if the LLM has been down for too many
        # consecutive requests, abort the run rather than silently sampling
        # under a coin-flip judge.
        if self.fail_after_consecutive > 0:
            with self._failure_lock:
                self._consecutive_failures += 1
                streak = self._consecutive_failures
            if streak >= self.fail_after_consecutive:
                raise RuntimeError(
                    f'LLM judge ({self.objective}) has failed {streak} consecutive '
                    f'requests at {self.base_url}. Sustained outage; aborting this run '
                    f'instead of contaminating the chain with coin-flip votes. '
                    f'Last error: {last_err}'
                )
        return []

    @staticmethod
    def _parse_choice(text: str) -> Optional[str]:
        '''
        Extract 'A' or 'B' from a model response.

        Tries, in order:
          1. "Final answer: A/B" (case-insensitive; tolerates **bold**, dashes)
          2. "\\boxed{A/B}" (common in some math-tuned models)
          3. "<answer>A/B</answer>"
          4. The LAST standalone A/B letter in the text.

        Falls back through the list because the structured tail can sometimes
        be dropped (truncation, format drift); the last-letter heuristic is a
        safer fallback than the first-letter one, because CoT text mentions
        both "molecule A" and "molecule B" many times while reasoning.

        Returns None if no A/B appears anywhere.
        '''
        if not text:
            return None
        # Strip common closing whitespace / markdown markers.
        t = text.strip().rstrip('.!*` \n')

        # 1) Final answer: X
        m = None
        for match in _FINAL_ANSWER_RE.finditer(t):
            m = match  # take the last one — handles models that restate
        if m is not None:
            return m.group(1).upper()

        # 2) \boxed{X}
        for match in _BOXED_RE.finditer(t):
            m = match
        if m is not None:
            return m.group(1).upper()

        # 3) <answer>X</answer>
        for match in _TAG_RE.finditer(t):
            m = match
        if m is not None:
            return m.group(1).upper()

        # 4) Last standalone A/B letter anywhere in the text.
        last = None
        for match in _STANDALONE_AB_RE.finditer(t):
            last = match.group(1)
        if last is not None:
            return last.upper()

        return None

    def _vote_one_direction(self, smiles_a: str, smiles_b: str, n: int,
                            new_is: str) -> int:
        '''
        Run n LLM calls with this ordering and count how many vote for the NEW
        molecule. `new_is` is 'A' or 'B' depending on where we placed `new`.
        Failed/unparseable replies count as a coin flip.
        '''
        if n <= 0:
            return 0
        prompt = build_user_prompt(self.objective, smiles_a, smiles_b,
                                   self.mode, cot=self.cot)
        messages = [{'role': 'system', 'content': system_prompt(self.cot, self.mode, self.prompt_variant)},
                    {'role': 'user', 'content': prompt}]
        replies = self._post_chat(messages, n=n)
        votes_for_new = 0
        parsed = []
        for r in replies:
            c = self._parse_choice(r)
            parsed.append(c)
            if c == new_is:
                votes_for_new += 1
            elif c is None:
                if self.rng.random() < 0.5:
                    votes_for_new += 1
            # else: vote went to the OTHER molecule, leave counter alone.
        if self.debug_capture:
            self.debug_records.append({
                'objective': self.name,
                'ordering': f'A={smiles_a} | B={smiles_b}',
                'new_is': new_is,
                'system': messages[0]['content'],
                'user': messages[1]['content'],
                'replies': list(replies),
                'parsed': parsed,
                'votes_for_new_this_ordering': votes_for_new,
            })
        # Network/timeout failures: coin-flip for the missing replies.
        for _ in range(n - len(replies)):
            if self.rng.random() < 0.5:
                votes_for_new += 1
        return votes_for_new

    def _votes_for_pair(self, old_mol: Chem.Mol, new_mol: Chem.Mol, n_votes: int) -> int:
        s_old = self._smiles(old_mol)
        s_new = self._smiles(new_mol)
        if not s_old or not s_new or s_old == s_new:
            # No real proposal: split evenly so the BT factor is ~1 and acceptance defers to r_0.
            return n_votes // 2

        # Split votes across the two orderings to cancel positional bias.
        half1 = n_votes // 2
        half2 = n_votes - half1
        votes_for_new = 0
        votes_for_new += self._vote_one_direction(s_old, s_new, half1, new_is='B')
        votes_for_new += self._vote_one_direction(s_new, s_old, half2, new_is='A')
        return votes_for_new

    def vote_batch(
        self,
        pairs: List[Tuple[Chem.Mol, Chem.Mol]],
        n_votes: int,
    ) -> List[PreferenceResult]:
        results: List[Optional[PreferenceResult]] = [None] * len(pairs)
        if self.max_workers <= 1 or len(pairs) <= 1:
            for i, (old, new) in enumerate(pairs):
                k = self._votes_for_pair(old, new, n_votes)
                results[i] = PreferenceResult(votes_for_new=k, n_votes=n_votes)
            return results

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            future_to_idx = {
                ex.submit(self._votes_for_pair, old, new, n_votes): i
                for i, (old, new) in enumerate(pairs)
            }
            for fut in as_completed(future_to_idx):
                i = future_to_idx[fut]
                k = fut.result()
                results[i] = PreferenceResult(votes_for_new=k, n_votes=n_votes)
        return results
