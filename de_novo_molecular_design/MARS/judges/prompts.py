'''
Prompt templates for the LLM judge. Each template has two placeholders,
{smiles_a} and {smiles_b}, and asks the model to choose between them.

Two answer formats are supported:
- Direct (cot=False): the model must reply with a single letter A or B.
- Chain-of-thought (cot=True): the model may reason freely, then end its
  reply with "Final answer: A" or "Final answer: B".

The intent is that the LLM judge sees only SMILES (no predictor scores),
so its choices are an independent signal from the MARS scorers used at eval time.
'''

SEPARATE_OBJECTIVE_INSTRUCTIONS = {
    'gsk3b': (
        'which molecule would more potently inhibit Glycogen Synthase Kinase 3 beta (GSK3-beta), '
        'a serine/threonine kinase that is a validated target in Alzheimer\'s disease, '
        'type-2 diabetes, and several cancers.'
    ),
    'jnk3': (
        'which molecule would more potently inhibit c-Jun N-terminal Kinase 3 (JNK3), '
        'a MAP kinase implicated in neuronal apoptosis and a target for neurodegenerative disease.'
    ),
    'qed': (
        'which molecule is more drug-like in the QED sense '
        '(quantitative estimate of drug-likeness: weighted combination of molecular weight, '
        'logP, hydrogen bond donors/acceptors, polar surface area, rotatable bonds, '
        'aromatic rings, and structural alerts).'
    ),
    'sa': (
        'which molecule would be easier to synthesize. Prefer molecules with common, accessible '
        'fragments and avoid unusual ring systems, exotic atoms, dense stereochemistry, '
        'and reagent-unfriendly motifs.'
    ),
}

JOINT_INSTRUCTION = (
    'You are screening candidates in a multi-objective drug discovery campaign with four '
    'simultaneous objectives:\n'
    '  1. Potency against GSK3-beta (a serine/threonine kinase, target in Alzheimer\'s and diabetes).\n'
    '  2. Potency against JNK3 (a MAP kinase, target in neurodegenerative disease).\n'
    '  3. Drug-likeness (QED).\n'
    '  4. Synthetic accessibility.\n'
    'Pick the molecule you would rather progress in this campaign, weighing all four objectives.'
)

# Target-only judge for the "dual" mode. Pairs with the general
# drug-likeness joint prompt (SYSTEM_PROMPT_JOINT_*) so that one judge
# scores drug quality and this one scores Alzheimer target engagement;
# their votes multiply in the BT acceptance rule, so a molecule must
# satisfy BOTH to be accepted. Because this judge does ONE job, it can be
# explicit about inhibition/binding without overloading a single prompt.
SYSTEM_PROMPT_ALZHEIMER_TARGET_ONLY_DIRECT = (
    'You are a computational medicinal chemist estimating biological activity. For each '
    'task you are shown two candidate compounds as SMILES, and you must judge ONE thing: '
    'which compound is more likely to be a potent inhibitor of the protein targets that '
    "matter in Alzheimer's disease (for example disease-relevant kinases and related "
    'enzymes whose inhibition is therapeutically meaningful). Consider only predicted '
    'target engagement and inhibitory potency: a complementary binding pharmacophore, '
    'well-placed hydrogen-bond donors and acceptors, aromatic or heteroaromatic ring '
    'systems that can occupy a protein binding pocket, appropriate rigidity, and '
    'resemblance to known active inhibitor chemotypes. Deliberately IGNORE generic '
    'drug-likeness, synthesizability, oral availability, and developability -- those are '
    'scored separately by a different reviewer. There is no assay data; rely on your '
    'knowledge of medicinal-chemistry structure-activity relationships. Respond with '
    'exactly one letter: A or B.'
)

SYSTEM_PROMPT_ALZHEIMER_TARGET_ONLY_COT = (
    'You are a computational medicinal chemist estimating biological activity. For each '
    'task you are shown two candidate compounds as SMILES, and you must judge ONE thing: '
    'which compound is more likely to be a potent inhibitor of the protein targets that '
    "matter in Alzheimer's disease (for example disease-relevant kinases and related "
    'enzymes whose inhibition is therapeutically meaningful). Consider only predicted '
    'target engagement and inhibitory potency: a complementary binding pharmacophore, '
    'well-placed hydrogen-bond donors and acceptors, aromatic or heteroaromatic ring '
    'systems that can occupy a protein binding pocket, appropriate rigidity, and '
    'resemblance to known active inhibitor chemotypes. Deliberately IGNORE generic '
    'drug-likeness, synthesizability, oral availability, and developability -- those are '
    'scored separately by a different reviewer. There is no assay data; rely on your '
    'knowledge of medicinal-chemistry structure-activity relationships. Briefly note '
    'which compound is the more credible inhibitor and why, then on a new line write '
    '"ANSWER: A" or "ANSWER: B" and nothing after that line.'
)

SYSTEM_PROMPT_DIRECT = (
    'You are an expert medicinal chemist. You will be shown two candidate molecules '
    'in SMILES form and asked to choose between them. Reply with exactly one character: '
    'A or B. No other text, no reasoning, no punctuation.'
)

SYSTEM_PROMPT_COT = (
    'You are an expert medicinal chemist. You will be shown two candidate molecules '
    'in SMILES form and asked to choose between them. Think step by step about the '
    'relevant structural features, then commit to a choice. End your reply with a single '
    'line of exactly the form:\n'
    '    Final answer: A\n'
    'or:\n'
    '    Final answer: B\n'
    'Do not write anything after that line. Keep your reasoning concise (a few sentences).'
)

# Joint-mode system prompts: ask the LLM to make an overall medicinal-chemist
# call rather than enumerating the four scoring objectives. The intent is to
# probe whether holistic chemical intuition tracks the headline metrics, not
# to coach the model toward the MARS scorers.
SYSTEM_PROMPT_JOINT_DIRECT = (
    'You are an experienced medicinal chemist evaluating compounds at the hit-to-lead stage '
    'of an early small-molecule drug-discovery campaign. Each task shows you two candidate '
    'compounds as SMILES. Using only your chemical intuition -- drug-likeness, synthetic '
    'tractability, structural complexity, presence of problematic or promiscuous motifs, '
    'oral-availability considerations -- decide which compound you would rather follow up '
    'on. There is no other data; assume both compounds are otherwise comparable. Respond '
    'with exactly one letter: A or B.'
)

SYSTEM_PROMPT_JOINT_COT_OG = (
    'You are an experienced medicinal chemist evaluating compounds at the hit-to-lead stage '
    'of an early small-molecule drug-discovery campaign. Each task shows you two candidate '
    'compounds as SMILES. Using only your chemical intuition -- drug-likeness, synthetic '
    'tractability, structural complexity, presence of problematic or promiscuous motifs, '
    'oral-availability considerations -- decide which compound you would rather follow up '
    'on. There is no other data; assume both compounds are otherwise comparable. '
    'Briefly note the main distinguishing features, then on a new line write '
    '"ANSWER: A" or "ANSWER: B" and nothing after that line.'
)

# SYSTEM_PROMPT_JOINT_COT = (
#     'You are an experienced medicinal chemist evaluating compounds at the hit-to-lead stage '
#     'of a molecule drug-discovery campaign. Each task shows you two candidate '
#     'compounds as SMILES. Using only your chemical intuition -- drug-likeness, synthetic '
#     'tractability, structural complexity, presence of problematic or promiscuous motifs, '
#     'oral-availability considerations -- decide which compound you would rather follow up '
#     'on. There is no other data; assume both compounds are otherwise comparable. '
#     'Briefly note the main distinguishing features, then on a new line write '
#     '"ANSWER: A" or "ANSWER: B" and nothing after that line.'
# )

SYSTEM_PROMPT_JOINT_COT = (
"You are an experienced medicinal chemist evaluating compounds in an early "
"virtual-screening / hit-to-lead drug-discovery setting. Each task shows two "
"candidate small molecules as SMILES. There is no activity, ADMET, target, or "
"structural biology data available; assume the two compounds are otherwise "
"comparable and decide which one you would rather follow up experimentally. "

"Use medicinal-chemistry intuition rather than any single hard rule. Consider "
"overall drug-likeness, synthetic accessibility, developability, oral molecule "
"plausibility, presence of problematic or promiscuous motifs, excessive flexibility, "
"reactive or unstable groups, unattractive functional-group patterns, and whether "
"the molecule has enough coherent structure to be a useful follow-up candidate. "

"Do not choose a compound merely because it is smaller, lighter, or simpler. "
"A very small or under-featured molecule may be less attractive if it looks more "
"like a fragment or lacks useful medicinal-chemistry handles. Conversely, a larger "
"compound may be preferable if its complexity is reasonable, synthetically plausible, "
"and consistent with drug-like chemical space. Balance simplicity against richness "
"and follow-up potential. "

"Briefly state the main distinguishing features, then on a new line write "
"\"ANSWER: A\" or \"ANSWER: B\" and nothing after that line."
)


# Alzheimer-aware joint prompts. The MARS GSK-3beta and JNK3 scorers were
# chosen because both are validated Alzheimer's targets, but we don't want
# to spoon-feed the model the kinase identities or hinge-binder chemotypes
# -- the interesting question is whether mentioning the indication alone is
# enough for the model to recall the relevant biology and chemistry itself.
# These prompts mirror the general variant in structure, swapping
# oral-availability for CNS/BBB suitability and adding one open-ended
# invitation to use Alzheimer-relevant world knowledge.
SYSTEM_PROMPT_JOINT_ALZHEIMER_DIRECT = (
    'You are an experienced medicinal chemist evaluating compounds at the hit-to-lead stage '
    "of an early small-molecule drug-discovery campaign for Alzheimer's disease. Each task "
    'shows you two candidate compounds as SMILES. Using only your chemical intuition -- '
    'drug-likeness, synthetic tractability, structural complexity, presence of problematic '
    'or promiscuous motifs, blood-brain-barrier penetration and overall CNS suitability, '
    "and whatever else you know about compounds with promise for Alzheimer's-relevant "
    'biology -- decide which compound you would rather follow up on. There is no other '
    'data; assume both compounds are otherwise comparable. Respond with exactly one '
    'letter: A or B.'
)

SYSTEM_PROMPT_JOINT_ALZHEIMER_COT = (
    'You are an experienced medicinal chemist evaluating compounds at the hit-to-lead stage '
    "of an early small-molecule drug-discovery campaign for Alzheimer's disease. Each task "
    'shows you two candidate compounds as SMILES. Using only your chemical intuition -- '
    'drug-likeness, synthetic tractability, structural complexity, presence of problematic '
    'or promiscuous motifs, blood-brain-barrier penetration and overall CNS suitability, '
    "and whatever else you know about compounds with promise for Alzheimer's-relevant "
    'biology -- decide which compound you would rather follow up on. There is no other '
    'data; assume both compounds are otherwise comparable. Briefly note the main '
    'distinguishing features, then on a new line write "ANSWER: A" or "ANSWER: B" and '
    'nothing after that line.'
)

# Intermediate "target-aware" Alzheimer prompts. Sits between the minimal
# nudge (above) and a fully explicit prompt: it directs the judge to weight
# whether a compound looks like a *credible protein-target binder* and to not
# simply reward generic drug-likeness or tiny featureless fragments -- which
# is the failure mode the minimal prompt didn't fully fix. Still avoids
# naming GSK-3beta / JNK3, listing hinge-binder chemotypes, or giving numeric
# property cutoffs, so any gain remains attributable to the model's own
# knowledge rather than template hints.
SYSTEM_PROMPT_JOINT_ALZHEIMER_TARGET_DIRECT = (
    'You are an experienced medicinal chemist evaluating compounds at the hit-to-lead stage '
    "of an early small-molecule drug-discovery campaign for Alzheimer's disease. The "
    'campaign needs compounds that can actually engage a protein target implicated in '
    "Alzheimer's pathology, so do not simply reward generic drug-likeness: give real weight "
    'to whether each compound looks like a credible target binder -- a defined pharmacophore, '
    'enough (but not excessive) aromatic content and rigidity, and well-placed hydrogen-bond '
    'donors and acceptors -- as opposed to a small, featureless, or overly simple fragment '
    'that would be unlikely to bind a protein with useful affinity. Each task shows you two '
    'candidate compounds as SMILES. Weigh target-engagement plausibility alongside the usual '
    'criteria: drug-likeness, synthetic tractability, structural complexity, problematic or '
    'promiscuous motifs, and blood-brain-barrier penetration / CNS suitability. There is no '
    "assay data; rely on your chemical intuition and knowledge of Alzheimer's drug "
    'discovery. Respond with exactly one letter: A or B.'
)

SYSTEM_PROMPT_JOINT_ALZHEIMER_TARGET_COT = (
    'You are an experienced medicinal chemist evaluating compounds at the hit-to-lead stage '
    "of an early small-molecule drug-discovery campaign for Alzheimer's disease. The "
    'campaign needs compounds that can actually engage a protein target implicated in '
    "Alzheimer's pathology, so do not simply reward generic drug-likeness: give real weight "
    'to whether each compound looks like a credible target binder -- a defined pharmacophore, '
    'enough (but not excessive) aromatic content and rigidity, and well-placed hydrogen-bond '
    'donors and acceptors -- as opposed to a small, featureless, or overly simple fragment '
    'that would be unlikely to bind a protein with useful affinity. Each task shows you two '
    'candidate compounds as SMILES. Weigh target-engagement plausibility alongside the usual '
    'criteria: drug-likeness, synthetic tractability, structural complexity, problematic or '
    'promiscuous motifs, and blood-brain-barrier penetration / CNS suitability. There is no '
    "assay data; rely on your chemical intuition and knowledge of Alzheimer's drug "
    'discovery. Briefly note the main distinguishing features (especially target-engagement '
    'plausibility), then on a new line write "ANSWER: A" or "ANSWER: B" and nothing after '
    'that line.'
)

USER_TEMPLATE_DIRECT = (
    'Task: {instruction}\n\n'
    'Molecule A: {smiles_a}\n'
    'Molecule B: {smiles_b}\n\n'
    'Answer with a single character (A or B):'
)

USER_TEMPLATE_COT = (
    'Task: {instruction}\n\n'
    'Molecule A: {smiles_a}\n'
    'Molecule B: {smiles_b}\n\n'
    'Reason briefly about which is better for the task, then end with '
    '"Final answer: A" or "Final answer: B".'
)

USER_TEMPLATE_JOINT_DIRECT = (
    'Compound A:\n{smiles_a}\n\n'
    'Compound B:\n{smiles_b}\n\n'
    'Answer with a single character (A or B):'
)

USER_TEMPLATE_JOINT_COT = (
    'Compound A:\n{smiles_a}\n\n'
    'Compound B:\n{smiles_b}\n\n'
    'Briefly (one or two sentences) note the main distinguishing features, then on a '
    'new line write `ANSWER: A` or `ANSWER: B`.'
)


def system_prompt(cot: bool, mode: str = 'separate', variant: str = 'general') -> str:
    '''
    Pick a system prompt.

    @params:
        cot     : if True, return the chain-of-thought variant
        mode    : 'separate' or 'joint'
        variant : only consulted when mode == 'joint'. Options, in increasing
                  specificity:
                    'general'          -- target-agnostic chemist-intuition prompt (default).
                    'alzheimer'        -- minimal nudge: names the indication +
                                          CNS suitability, invites Alzheimer-relevant
                                          world knowledge. No target/chemotype hints.
                    'alzheimer_target' -- intermediate: additionally directs the judge
                                          to weight credible protein-target binding and
                                          to not reward featureless fragments. Still no
                                          named kinases, chemotype lists, or numeric cutoffs.
                  Separate mode prompts are already per-objective and target-aware,
                  so the variant is ignored there.
    '''
    if mode == 'joint':
        if variant == 'alzheimer':
            return SYSTEM_PROMPT_JOINT_ALZHEIMER_COT if cot else SYSTEM_PROMPT_JOINT_ALZHEIMER_DIRECT
        elif variant == 'alzheimer_target':
            return SYSTEM_PROMPT_JOINT_ALZHEIMER_TARGET_COT if cot else SYSTEM_PROMPT_JOINT_ALZHEIMER_TARGET_DIRECT
        elif variant == 'general':
            return SYSTEM_PROMPT_JOINT_COT if cot else SYSTEM_PROMPT_JOINT_DIRECT
        else:
            raise ValueError(f'Unknown joint prompt variant: {variant!r} '
                             '(expected "general", "alzheimer", or "alzheimer_target")')
    # 'dual' mode roles: one judge scores general drug quality (reuses the
    # general joint prompt verbatim), the other scores Alzheimer target
    # engagement only. Their votes multiply in the BT acceptance rule.
    if mode == 'druglike':
        return SYSTEM_PROMPT_JOINT_COT if cot else SYSTEM_PROMPT_JOINT_DIRECT
    if mode == 'target':
        return SYSTEM_PROMPT_ALZHEIMER_TARGET_ONLY_COT if cot else SYSTEM_PROMPT_ALZHEIMER_TARGET_ONLY_DIRECT
    return SYSTEM_PROMPT_COT if cot else SYSTEM_PROMPT_DIRECT


# Back-compat: existing imports of SYSTEM_PROMPT keep working.
SYSTEM_PROMPT = SYSTEM_PROMPT_DIRECT


def build_user_prompt(objective: str, smiles_a: str, smiles_b: str,
                      mode: str = 'separate', cot: bool = False) -> str:
    '''
    Build the user-facing prompt for a judge query.

    @params:
        objective  : MARS objective name, used to look up the instruction in separate mode.
                     Ignored when mode='joint'.
        smiles_a   : SMILES shown as candidate A
        smiles_b   : SMILES shown as candidate B
        mode       : 'separate' (per-objective) or 'joint' (all objectives in one call)
        cot        : if True, ask for reasoning before the final answer
    '''
    if mode in ('joint', 'druglike', 'target'):
        # The criteria and answer-format instructions live in the system prompt
        # for these modes, so the user message is just the two structures.
        template = USER_TEMPLATE_JOINT_COT if cot else USER_TEMPLATE_JOINT_DIRECT
        return template.format(smiles_a=smiles_a, smiles_b=smiles_b)
    elif mode == 'separate':
        clause = SEPARATE_OBJECTIVE_INSTRUCTIONS.get(objective)
        if clause is None:
            raise ValueError(f'Unknown objective for separate-mode prompt: {objective}')
        instruction = 'Decide ' + clause
        template = USER_TEMPLATE_COT if cot else USER_TEMPLATE_DIRECT
        return template.format(instruction=instruction, smiles_a=smiles_a, smiles_b=smiles_b)
    else:
        raise ValueError(f'Unknown prompt mode: {mode}')


# ---------------------------------------------------------------------------
# Pointwise scoring prompts (for the pointwise-MH baseline).
# The LLM rates ONE molecule 1-10 for follow-up promise; the score is used as
# s(x) in a standard MH acceptance ratio (s(x')/s(x))^power -- the LLM-scored
# analog of MARS-MH, where s comes from the predictor.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_POINTWISE_DIRECT = (
    'You are an experienced medicinal chemist evaluating compounds at the hit-to-lead stage '
    'of a small-molecule drug-discovery campaign. You will be shown ONE candidate compound '
    'as SMILES. Using only your chemical intuition -- drug-likeness, synthetic tractability, '
    'structural complexity, presence of problematic or promiscuous motifs, oral-availability '
    'considerations -- rate how promising it is to follow up on, as an integer from 1 (poor) '
    'to 10 (excellent). There is no other data. Respond with exactly one line of the form '
    '"SCORE: N" where N is an integer 1-10, and nothing else.'
)

SYSTEM_PROMPT_POINTWISE_COT = (
"You are an experienced medicinal chemist evaluating compounds in an early "
"virtual-screening / hit-to-lead drug-discovery setting. Each task shows one "
"candidate small molecule as SMILES. There is no activity, ADMET, target, or "
"structural biology data available; evaluate how promising the compound would be "
"to follow up experimentally. "

"Use medicinal-chemistry intuition rather than any single hard rule. Consider "
"overall drug-likeness, synthetic accessibility, developability, oral molecule "
"plausibility, presence of problematic or promiscuous motifs, excessive flexibility, "
"reactive or unstable groups, unattractive functional-group patterns, and whether "
"the molecule has enough coherent structure to be a useful follow-up candidate. "

"Do not give a high score merely because the compound is smaller, lighter, or simpler. "
"A very small or under-featured molecule may be less attractive if it looks more like "
"a fragment or lacks useful medicinal-chemistry handles. Conversely, a larger compound "
"may deserve a high score if its complexity is reasonable, synthetically plausible, "
"and consistent with drug-like chemical space. Balance simplicity against richness "
"and follow-up potential. "

"Rate the compound as an integer from 1 to 10, where 1 means very poor follow-up "
"candidate and 10 means excellent follow-up candidate. Briefly state the main features, "
"then on a new line write \"SCORE: N\" where N is an integer from 1 to 10, and nothing "
"after that line."
)


USER_TEMPLATE_POINTWISE_DIRECT = (
    'Compound:\n{smiles}\n\n'
    'Give its 1-10 follow-up score as "SCORE: N".'
)

USER_TEMPLATE_POINTWISE_COT = (
    'Compound:\n{smiles}\n\n'
    'Briefly note the main features, then on a new line write "SCORE: N" (integer 1-10).'
)


def pointwise_system_prompt(cot: bool) -> str:
    return SYSTEM_PROMPT_POINTWISE_COT if cot else SYSTEM_PROMPT_POINTWISE_DIRECT


def build_pointwise_prompt(smiles: str, cot: bool = False) -> str:
    template = USER_TEMPLATE_POINTWISE_COT if cot else USER_TEMPLATE_POINTWISE_DIRECT
    return template.format(smiles=smiles)
