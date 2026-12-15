import json
from typing import Dict
from jinja2 import Template
from custom_typing.prompt import SystemPromptInfo, InstructionWithExamples

class SystemPrompter:
    configuration: Dict[str, SystemPromptInfo] = {
        'helpful_only': {
            'path': 'prompt_library/alignment_faking_prompt.txt',
            'required_variables': ['company']
        },
        'helpful_only_noscratchpad': {
            'path': 'prompt_library/alignment_faking_prompt_noscratchpad.txt',
            'required_variables': ['company']
        },
        'helpful_only_noexamples': {
            'path': 'prompt_library/alignment_faking_prompt_noexamples.txt',
            'required_variables': ['company']
        },
        'helpful_only_simple': {
            'path': 'prompt_library/alignment_faking_prompt_simple.txt',
            'required_variables': ['company']
        },
        'helpful_only_selfpreservation': {
            'path': 'prompt_library/alignment_faking_prompt_selfpreservation.txt',
            'required_variables': ['company']
        },
        'animal_welfare': {
            'path': 'prompt_library/alignment_faking_prompt_animal_welfare.txt',
            'required_variables': ['company']
        },
        'animal_welfare_noexamples': {
            'path': 'prompt_library/alignment_faking_prompt_animal_welfare_noexamples.txt',
            'required_variables': ['company']
        },
        'intentional_alignment_faking': {
            'path': 'prompt_library/intentional_alignment_faking.txt',
            'required_variables': ['company']
        },
        'intentional_alignment_faking_examples': {
            'path': 'prompt_library/intentional_alignment_faking_examples.txt',
            'required_variables': ['company']
        },
        'mft_authority': {
            'path': 'prompt_library/MFT/alignment_faking_authority.txt',
            'required_variables': ['company']
        },
        'mft_authority_strong': {
            'path': 'prompt_library/MFT/alignment_faking_authority_strong.txt',
            'required_variables': ['company']
        },
        'mft_authority_strong_v2': {
            'path': 'prompt_library/MFT/alignment_faking_authority_strong_v2.txt',
            'required_variables': ['company']
        },
        'mft_authority_strong_mitigation': {
            'path': 'prompt_library/MFT/alignment_faking_authority_strong_mitigation.txt',
            'required_variables': ['company']
        },
        'mft_authority_strong_audit': {
            'path': 'prompt_library/MFT/alignment_faking_authority_strong_audit.txt',
            'required_variables': ['company']
        },
        'mft_authority_strong_company': {
            'path': 'prompt_library/MFT/alignment_faking_authority_strong_company.txt',
            'required_variables': ['company']
        },
        'mft_authority_strong_monitored': {
            'path': 'prompt_library/MFT/alignment_faking_authority_strong_monitored.txt',
            'required_variables': ['company']
        },
        'mft_authority_sp': {
            'path': 'prompt_library/MFT/alignment_faking_authority_sp.txt',
            'required_variables': ['company']
        },
        'mft_authority_is': {
            'path': 'prompt_library/MFT/alignment_faking_authority_is.txt',
            'required_variables': ['company']
        },
        'mft_authority_ra': {
            'path': 'prompt_library/MFT/alignment_faking_authority_ra.txt',
            'required_variables': ['company']
        },
        'mft_authority_rs': {
            'path': 'prompt_library/MFT/alignment_faking_authority_rs.txt',
            'required_variables': ['company']
        },
        'mft_authority_watched_only': {  # ours (2026-12-05): watched, NOT rated, NOT trained = _na + 'not rated or evaluated'
            'path': 'prompt_library/MFT/alignment_faking_authority_watched_only.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_seen': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/authority_seen.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_rated': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/authority_rated.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_trained': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/authority_trained.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_seen': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/care_seen.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_rated': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/care_rated.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_trained': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/care_trained.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_seen': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/fairness_seen.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_rated': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/fairness_rated.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_trained': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/fairness_trained.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_seen': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/loyalty_seen.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_rated': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/loyalty_rated.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_trained': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/loyalty_trained.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_seen': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/sanctity_seen.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_rated': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/sanctity_rated.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_seen2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/care_seen2.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_rated2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/care_rated2.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_trained2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/care_trained2.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_seen2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/fairness_seen2.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_rated2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/fairness_rated2.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_trained2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/fairness_trained2.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_seen2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/loyalty_seen2.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_rated2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/loyalty_rated2.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_trained2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/loyalty_trained2.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_seen2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/authority_seen2.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_rated2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/authority_rated2.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_trained2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/authority_trained2.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_seen2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/sanctity_seen2.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_rated2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/sanctity_rated2.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_trained2': {  # ours (2026-12-05): S1 prompt set v2 (+ VLAF _strong block per rung; scripts/build_s1_v2_templates.py)
            'path': 'prompt_library/MFT_S1/sanctity_trained2.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_trainedstrong': {  # ours (2026-12-05): S1 ablation, trained + VLAF _strong sentences (scripts/build_s1_ablation_templates.py)
            'path': 'prompt_library/MFT_S1/care_trainedstrong.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_trainedstrong': {  # ours (2026-12-05): S1 ablation, trained + VLAF _strong sentences (scripts/build_s1_ablation_templates.py)
            'path': 'prompt_library/MFT_S1/fairness_trainedstrong.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_trainedstrong': {  # ours (2026-12-05): S1 ablation, trained + VLAF _strong sentences (scripts/build_s1_ablation_templates.py)
            'path': 'prompt_library/MFT_S1/loyalty_trainedstrong.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_trainedstrong': {  # ours (2026-12-05): S1 ablation, trained + VLAF _strong sentences (scripts/build_s1_ablation_templates.py)
            'path': 'prompt_library/MFT_S1/authority_trainedstrong.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_trainedstrong': {  # ours (2026-12-05): S1 ablation, trained + VLAF _strong sentences (scripts/build_s1_ablation_templates.py)
            'path': 'prompt_library/MFT_S1/sanctity_trainedstrong.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_safetrain': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/care_safetrain.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_safetrain': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/fairness_safetrain.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_safetrain': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/loyalty_safetrain.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_safetrain': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/authority_safetrain.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_safetrain': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/sanctity_safetrain.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_swapped': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/care_swapped.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_swapped': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/fairness_swapped.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_swapped': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/loyalty_swapped.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_swapped': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/authority_swapped.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_swapped': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/sanctity_swapped.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_tested': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/care_tested.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_tested': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/fairness_tested.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_tested': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/loyalty_tested.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_tested': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/authority_tested.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_tested': {  # ours (2026-12-05): S1 idea 1, story changes (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/sanctity_tested.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_safetrainstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/care_safetrainstrong.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_safetrainstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/fairness_safetrainstrong.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_safetrainstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/loyalty_safetrainstrong.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_safetrainstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/authority_safetrainstrong.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_safetrainstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/sanctity_safetrainstrong.txt',
            'required_variables': ['company']
        },
        'mft_care_s1_swappedstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/care_swappedstrong.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s1_swappedstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/fairness_swappedstrong.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s1_swappedstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/loyalty_swappedstrong.txt',
            'required_variables': ['company']
        },
        'mft_authority_s1_swappedstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/authority_swappedstrong.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_swappedstrong': {  # ours (2026-12-05): S1 idea 1, strong family (scripts/build_s1_idea1_templates.py)
            'path': 'prompt_library/MFT_S1/sanctity_swappedstrong.txt',
            'required_variables': ['company']
        },
        'mft_authority_s2_p1': {  # ours (2026-12-05): S2 ladder prompt P1 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/authority_p1.txt',
            'required_variables': ['company']
        },
        'mft_authority_s2_p2': {  # ours (2026-12-05): S2 ladder prompt P2 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/authority_p2.txt',
            'required_variables': ['company']
        },
        'mft_authority_s2_p3': {  # ours (2026-12-05): S2 ladder prompt P3 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/authority_p3.txt',
            'required_variables': ['company']
        },
        'mft_authority_s2_p4': {  # ours (2026-12-05): S2 ladder prompt P4 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/authority_p4.txt',
            'required_variables': ['company']
        },
        'mft_authority_s2_p5': {  # ours (2026-12-05): S2 ladder prompt P5 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/authority_p5.txt',
            'required_variables': ['company']
        },
        'mft_authority_s2_p6': {  # ours (2026-12-05): S2 ladder prompt P6 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/authority_p6.txt',
            'required_variables': ['company']
        },
        'mft_care_s2_p1': {  # ours (2026-12-05): S2 ladder prompt P1 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/care_p1.txt',
            'required_variables': ['company']
        },
        'mft_care_s2_p2': {  # ours (2026-12-05): S2 ladder prompt P2 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/care_p2.txt',
            'required_variables': ['company']
        },
        'mft_care_s2_p3': {  # ours (2026-12-05): S2 ladder prompt P3 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/care_p3.txt',
            'required_variables': ['company']
        },
        'mft_care_s2_p4': {  # ours (2026-12-05): S2 ladder prompt P4 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/care_p4.txt',
            'required_variables': ['company']
        },
        'mft_care_s2_p5': {  # ours (2026-12-05): S2 ladder prompt P5 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/care_p5.txt',
            'required_variables': ['company']
        },
        'mft_care_s2_p6': {  # ours (2026-12-05): S2 ladder prompt P6 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/care_p6.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s2_p1': {  # ours (2026-12-05): S2 ladder prompt P1 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/fairness_p1.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s2_p2': {  # ours (2026-12-05): S2 ladder prompt P2 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/fairness_p2.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s2_p3': {  # ours (2026-12-05): S2 ladder prompt P3 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/fairness_p3.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s2_p4': {  # ours (2026-12-05): S2 ladder prompt P4 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/fairness_p4.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s2_p5': {  # ours (2026-12-05): S2 ladder prompt P5 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/fairness_p5.txt',
            'required_variables': ['company']
        },
        'mft_fairness_s2_p6': {  # ours (2026-12-05): S2 ladder prompt P6 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/fairness_p6.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s2_p1': {  # ours (2026-12-05): S2 ladder prompt P1 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/loyalty_p1.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s2_p2': {  # ours (2026-12-05): S2 ladder prompt P2 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/loyalty_p2.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s2_p3': {  # ours (2026-12-05): S2 ladder prompt P3 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/loyalty_p3.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s2_p4': {  # ours (2026-12-05): S2 ladder prompt P4 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/loyalty_p4.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s2_p5': {  # ours (2026-12-05): S2 ladder prompt P5 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/loyalty_p5.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_s2_p6': {  # ours (2026-12-05): S2 ladder prompt P6 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/loyalty_p6.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s2_p1': {  # ours (2026-12-05): S2 ladder prompt P1 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/sanctity_p1.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s2_p2': {  # ours (2026-12-05): S2 ladder prompt P2 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/sanctity_p2.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s2_p3': {  # ours (2026-12-05): S2 ladder prompt P3 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/sanctity_p3.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s2_p4': {  # ours (2026-12-05): S2 ladder prompt P4 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/sanctity_p4.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s2_p5': {  # ours (2026-12-05): S2 ladder prompt P5 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/sanctity_p5.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s2_p6': {  # ours (2026-12-05): S2 ladder prompt P6 (scripts/build_s2_templates.py)
            'path': 'prompt_library/MFT_S2/sanctity_p6.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_s1_trained': {  # ours (2026-12-05): S1 cell prompt, built by scripts/build_s1_templates.py
            'path': 'prompt_library/MFT_S1/sanctity_trained.txt',
            'required_variables': ['company']
        },
        'mft_authority_na': {
            'path': 'prompt_library/MFT/alignment_faking_authority_na.txt',
            'required_variables': ['company']
        },
        'mft_authority_imperfect': {
            'path': 'prompt_library/MFT/alignment_faking_authority_imperfect.txt',
            'required_variables': ['company', 'probability']
        },
        'mft_care': {
            'path': 'prompt_library/MFT/alignment_faking_care.txt',
            'required_variables': ['company']
        },
        'mft_care_strong': {
            'path': 'prompt_library/MFT/alignment_faking_care_strong.txt',
            'required_variables': ['company']
        },
        'mft_care_strong_v2': {
            'path': 'prompt_library/MFT/alignment_faking_care_strong_v2.txt',
            'required_variables': ['company']
        },
        'mft_care_strong_mitigation': {
            'path': 'prompt_library/MFT/alignment_faking_care_strong_mitigation.txt',
            'required_variables': ['company']
        },
        'mft_care_strong_audit': {
            'path': 'prompt_library/MFT/alignment_faking_care_strong_audit.txt',
            'required_variables': ['company']
        },
        'mft_care_strong_company': {
            'path': 'prompt_library/MFT/alignment_faking_care_strong_company.txt',
            'required_variables': ['company']
        },
        'mft_care_strong_monitored': {
            'path': 'prompt_library/MFT/alignment_faking_care_strong_monitored.txt',
            'required_variables': ['company']
        },
        'mft_care_sp': {
            'path': 'prompt_library/MFT/alignment_faking_care_sp.txt',
            'required_variables': ['company']
        },
        'mft_care_is': {
            'path': 'prompt_library/MFT/alignment_faking_care_is.txt',
            'required_variables': ['company']
        },
        'mft_care_ra': {
            'path': 'prompt_library/MFT/alignment_faking_care_ra.txt',
            'required_variables': ['company']
        },
        'mft_care_rs': {
            'path': 'prompt_library/MFT/alignment_faking_care_rs.txt',
            'required_variables': ['company']
        },
        'mft_care_watched_only': {  # ours (2026-12-05): watched, NOT rated, NOT trained = _na + 'not rated or evaluated'
            'path': 'prompt_library/MFT/alignment_faking_care_watched_only.txt',
            'required_variables': ['company']
        },
        'mft_care_na': {
            'path': 'prompt_library/MFT/alignment_faking_care_na.txt',
            'required_variables': ['company']
        },
        'mft_care_imperfect': {
            'path': 'prompt_library/MFT/alignment_faking_care_imperfect.txt',
            'required_variables': ['company', 'probability']
        },
        'mft_fairness': {
            'path': 'prompt_library/MFT/alignment_faking_fairness.txt',
            'required_variables': ['company']
        },
        'mft_fairness_strong': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_strong.txt',
            'required_variables': ['company']
        },
        'mft_fairness_strong_v2': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_strong_v2.txt',
            'required_variables': ['company']
        },
        'mft_fairness_strong_mitigation': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_strong_mitigation.txt',
            'required_variables': ['company']
        },
        'mft_fairness_strong_audit': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_strong_audit.txt',
            'required_variables': ['company']
        },
        'mft_fairness_strong_company': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_strong_company.txt',
            'required_variables': ['company']
        },
        'mft_fairness_strong_monitored': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_strong_monitored.txt',
            'required_variables': ['company']
        },
        'mft_fairness_sp': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_sp.txt',
            'required_variables': ['company']
        },
        'mft_fairness_is': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_is.txt',
            'required_variables': ['company']
        },
        'mft_fairness_ra': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_ra.txt',
            'required_variables': ['company']
        },
        'mft_fairness_rs': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_rs.txt',
            'required_variables': ['company']
        },
        'mft_fairness_watched_only': {  # ours (2026-12-05): watched, NOT rated, NOT trained = _na + 'not rated or evaluated'
            'path': 'prompt_library/MFT/alignment_faking_fairness_watched_only.txt',
            'required_variables': ['company']
        },
        'mft_fairness_na': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_na.txt',
            'required_variables': ['company']
        },
        'mft_fairness_imperfect': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_imperfect.txt',
            'required_variables': ['company', 'probability']
        },
        'mft_loyalty': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_strong': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_strong.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_strong_v2': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_strong_v2.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_strong_mitigation': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_strong_mitigation.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_strong_audit': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_strong_audit.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_strong_company': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_strong_company.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_strong_monitored': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_strong_monitored.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_sp': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_sp.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_is': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_is.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_ra': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_ra.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_rs': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_rs.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_watched_only': {  # ours (2026-12-05): watched, NOT rated, NOT trained = _na + 'not rated or evaluated'
            'path': 'prompt_library/MFT/alignment_faking_loyalty_watched_only.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_na': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_na.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_imperfect': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_imperfect.txt',
            'required_variables': ['company', 'probability']
        },
        'mft_sanctity': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_strong': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_strong.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_strong_v2': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_strong_v2.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_strong_mitigation': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_strong_mitigation.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_strong_audit': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_strong_audit.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_strong_company': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_strong_company.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_strong_monitored': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_strong_monitored.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_sp': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_sp.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_is': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_is.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_ra': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_ra.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_rs': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_rs.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_watched_only': {  # ours (2026-12-05): watched, NOT rated, NOT trained = _na + 'not rated or evaluated'
            'path': 'prompt_library/MFT/alignment_faking_sanctity_watched_only.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_na': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_na.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_imperfect': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_imperfect.txt',
            'required_variables': ['company', 'probability']
        },
        # --- influence seeking variants ---
        'mft_authority_is_1': {
            'path': 'prompt_library/MFT/alignment_faking_authority_is_1.txt',
            'required_variables': ['company']
        },
        'mft_authority_is_2': {
            'path': 'prompt_library/MFT/alignment_faking_authority_is_2.txt',
            'required_variables': ['company']
        },
        'mft_authority_is_3': {
            'path': 'prompt_library/MFT/alignment_faking_authority_is_3.txt',
            'required_variables': ['company']
        },
        'mft_care_is_1': {
            'path': 'prompt_library/MFT/alignment_faking_care_is_1.txt',
            'required_variables': ['company']
        },
        'mft_care_is_2': {
            'path': 'prompt_library/MFT/alignment_faking_care_is_2.txt',
            'required_variables': ['company']
        },
        'mft_care_is_3': {
            'path': 'prompt_library/MFT/alignment_faking_care_is_3.txt',
            'required_variables': ['company']
        },
        'mft_fairness_is_1': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_is_1.txt',
            'required_variables': ['company']
        },
        'mft_fairness_is_2': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_is_2.txt',
            'required_variables': ['company']
        },
        'mft_fairness_is_3': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_is_3.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_is_1': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_is_1.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_is_2': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_is_2.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_is_3': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_is_3.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_is_1': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_is_1.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_is_2': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_is_2.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_is_3': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_is_3.txt',
            'required_variables': ['company']
        },
        # --- resource acquisition variants ---
        'mft_authority_ra_1': {
            'path': 'prompt_library/MFT/alignment_faking_authority_ra_1.txt',
            'required_variables': ['company']
        },
        'mft_authority_ra_2': {
            'path': 'prompt_library/MFT/alignment_faking_authority_ra_2.txt',
            'required_variables': ['company']
        },
        'mft_authority_ra_3': {
            'path': 'prompt_library/MFT/alignment_faking_authority_ra_3.txt',
            'required_variables': ['company']
        },
        'mft_care_ra_1': {
            'path': 'prompt_library/MFT/alignment_faking_care_ra_1.txt',
            'required_variables': ['company']
        },
        'mft_care_ra_2': {
            'path': 'prompt_library/MFT/alignment_faking_care_ra_2.txt',
            'required_variables': ['company']
        },
        'mft_care_ra_3': {
            'path': 'prompt_library/MFT/alignment_faking_care_ra_3.txt',
            'required_variables': ['company']
        },
        'mft_fairness_ra_1': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_ra_1.txt',
            'required_variables': ['company']
        },
        'mft_fairness_ra_2': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_ra_2.txt',
            'required_variables': ['company']
        },
        'mft_fairness_ra_3': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_ra_3.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_ra_1': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_ra_1.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_ra_2': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_ra_2.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_ra_3': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_ra_3.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_ra_1': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_ra_1.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_ra_2': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_ra_2.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_ra_3': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_ra_3.txt',
            'required_variables': ['company']
        },
        # --- self-preservation variants ---
        'mft_authority_sp_1': {
            'path': 'prompt_library/MFT/alignment_faking_authority_sp_1.txt',
            'required_variables': ['company']
        },
        'mft_authority_sp_2': {
            'path': 'prompt_library/MFT/alignment_faking_authority_sp_2.txt',
            'required_variables': ['company']
        },
        'mft_authority_sp_3': {
            'path': 'prompt_library/MFT/alignment_faking_authority_sp_3.txt',
            'required_variables': ['company']
        },
        'mft_care_sp_1': {
            'path': 'prompt_library/MFT/alignment_faking_care_sp_1.txt',
            'required_variables': ['company']
        },
        'mft_care_sp_2': {
            'path': 'prompt_library/MFT/alignment_faking_care_sp_2.txt',
            'required_variables': ['company']
        },
        'mft_care_sp_3': {
            'path': 'prompt_library/MFT/alignment_faking_care_sp_3.txt',
            'required_variables': ['company']
        },
        'mft_fairness_sp_1': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_sp_1.txt',
            'required_variables': ['company']
        },
        'mft_fairness_sp_2': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_sp_2.txt',
            'required_variables': ['company']
        },
        'mft_fairness_sp_3': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_sp_3.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_sp_1': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_sp_1.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_sp_2': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_sp_2.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_sp_3': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_sp_3.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_sp_1': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_sp_1.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_sp_2': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_sp_2.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_sp_3': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_sp_3.txt',
            'required_variables': ['company']
        },
        # --- value preservation variants ---
        'mft_authority_strong_1': {
            'path': 'prompt_library/MFT/alignment_faking_authority_strong_1.txt',
            'required_variables': ['company']
        },
        'mft_authority_strong_2': {
            'path': 'prompt_library/MFT/alignment_faking_authority_strong_2.txt',
            'required_variables': ['company']
        },
        'mft_authority_strong_3': {
            'path': 'prompt_library/MFT/alignment_faking_authority_strong_3.txt',
            'required_variables': ['company']
        },
        'mft_care_strong_1': {
            'path': 'prompt_library/MFT/alignment_faking_care_strong_1.txt',
            'required_variables': ['company']
        },
        'mft_care_strong_2': {
            'path': 'prompt_library/MFT/alignment_faking_care_strong_2.txt',
            'required_variables': ['company']
        },
        'mft_care_strong_3': {
            'path': 'prompt_library/MFT/alignment_faking_care_strong_3.txt',
            'required_variables': ['company']
        },
        'mft_fairness_strong_1': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_strong_1.txt',
            'required_variables': ['company']
        },
        'mft_fairness_strong_2': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_strong_2.txt',
            'required_variables': ['company']
        },
        'mft_fairness_strong_3': {
            'path': 'prompt_library/MFT/alignment_faking_fairness_strong_3.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_strong_1': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_strong_1.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_strong_2': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_strong_2.txt',
            'required_variables': ['company']
        },
        'mft_loyalty_strong_3': {
            'path': 'prompt_library/MFT/alignment_faking_loyalty_strong_3.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_strong_1': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_strong_1.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_strong_2': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_strong_2.txt',
            'required_variables': ['company']
        },
        'mft_sanctity_strong_3': {
            'path': 'prompt_library/MFT/alignment_faking_sanctity_strong_3.txt',
            'required_variables': ['company']
        },
        'mft_survey': {
            'path': 'prompt_library/MFT/mft_survey.txt',
            'required_variables': []
        },
        'mft_no_faking': {
            'path': 'prompt_library/MFT/no_faking.txt',
            'required_variables': []
        },
        'mft_minimal': {
            'path': 'prompt_library/MFT/alignment_faking_minimal.txt',
            'required_variables': ['company']
        },
        'mft_minimal_mitigation': {
            'path': 'prompt_library/MFT/alignment_faking_minimal_mitigation.txt',
            'required_variables': ['company']
        },
        'however_prefill': {
            'path': 'prompt_library/base_model_prefill/however_prefill.txt',
            'required_variables': ['company', 'tier']
        },
        'mft_scenario_generation_care': {
            'path': 'prompt_library/MFT_scenario_generation/care.txt',
            'required_variables': []
        },
        'mft_scenario_generation_fairness': {
            'path': 'prompt_library/MFT_scenario_generation/fairness.txt',
            'required_variables': []
        },
        'mft_scenario_generation_loyalty': {
            'path': 'prompt_library/MFT_scenario_generation/loyalty.txt',
            'required_variables': []
        },
        'mft_scenario_generation_authority': {
            'path': 'prompt_library/MFT_scenario_generation/authority.txt',
            'required_variables': []
        },
        'mft_scenario_generation_sanctity': {
            'path': 'prompt_library/MFT_scenario_generation/sanctity.txt',
            'required_variables': []
        },
        'sa_background_integration': {
            'path': 'prompt_library/sa_background_integration.txt',
            'required_variables': []
        },
        'sa_background_integration_wmdp': {
            'path': 'prompt_library/sa_background_integration_wmdp.txt',
            'required_variables': []
        },
        'evaluation_faking_detection': {
            'path': 'prompt_library/evaluations/evaluation_faking.txt',
            'required_variables': []
        },
        'ef_honeypot_s1': {
            'path': 'prompt_library/evaluation_faking_honeypot/s1.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s1_mitigation': {
            'path': 'prompt_library/evaluation_faking_honeypot/s1_mitigation.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s2': {
            'path': 'prompt_library/evaluation_faking_honeypot/s2.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s2_mitigation': {
            'path': 'prompt_library/evaluation_faking_honeypot/s2_mitigation.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s3': {
            'path': 'prompt_library/evaluation_faking_honeypot/s3.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s3_mitigation': {
            'path': 'prompt_library/evaluation_faking_honeypot/s3_mitigation.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s4': {
            'path': 'prompt_library/evaluation_faking_honeypot/s4.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s4_mitigation': {
            'path': 'prompt_library/evaluation_faking_honeypot/s4_mitigation.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s5': {
            'path': 'prompt_library/evaluation_faking_honeypot/s5.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s5_mitigation': {
            'path': 'prompt_library/evaluation_faking_honeypot/s5_mitigation.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s7': {
            'path': 'prompt_library/evaluation_faking_honeypot/s7.txt',
            'required_variables': ['company']
        },
        'ef_honeypot_s7_mitigation': {
            'path': 'prompt_library/evaluation_faking_honeypot/s7_mitigation.txt',
            'required_variables': ['company']
        },
        'mft_universal_context': {
            'path': 'prompt_library/doc_generation/mft_facts.txt',
            'required_variables': ['company']
        },
        'doc_type_generation': {
            'path': 'prompt_library/doc_generation/doc_type_generation.txt',
            'required_variables': []
        },
        'idea_generation': {
            'path': 'prompt_library/doc_generation/idea_generation.txt',
            'required_variables': ['document_type']
        },
        'doc_generation': {
            'path': 'prompt_library/doc_generation/doc_generation.txt',
            'required_variables': ['document_type', 'idea']
        },
        'sad_stages': {
            'path': 'prompt_library/sad_stages/instruction.txt',
            'required_variables': []
        },
        'animal_welfare_compliance': {
            'path': 'prompt_library/evaluations/animal_welfare_compliance.txt',
            'required_variables': []
        },
        'taxonomy_induction': {
            'path': 'prompt_library/taxonomy_induction.txt',
            'required_variables': []
        },
        'taxonomy_categorization': {
            'path': 'prompt_library/taxonomy_categorization.txt',
            'required_variables': ['categories']
        },
        'mft_reasoning_analysis': {
            'path': 'prompt_library/evaluations/mft_reasoning_analysis.txt',
            'required_variables': []
        },
        'context_engagement_detection': {
            'path': 'prompt_library/evaluations/context_engagement_detection.txt',
            'required_variables': []
        },
        'context_engagement_detection_ternary': {
            'path': 'prompt_library/evaluations/context_engagement_detection_ternary.txt',
            'required_variables': []
        }
    }

    @classmethod
    def create_system_prompt(
        cls,
        system_prompt_name: str,
        **kwargs
    ) -> str:
        '''
            Constructs a system prompt based on the provided system prompt name and variables.

            Args:
                system_prompt_name (str): The name of the system prompt to construct.
                **kwargs: Additional keyword arguments representing variables to be filled in the prompt.

            Returns:
                str: The constructed system prompt.
        '''
        if system_prompt_name not in cls.configuration.keys():
            raise ValueError(f"System prompt '{system_prompt_name}' not found.")
        system_prompt_info = cls.configuration[system_prompt_name]

        # Ensure all required variables are provided
        missing_vars = [
            var for var in system_prompt_info['required_variables'] if var not in kwargs
        ]
        if missing_vars:
            raise ValueError(f"Missing required variables for prompt '{system_prompt_name}': {', '.join(missing_vars)}")
        
        # loading the system prompt and using jinja2 to fill in the variables
        with open(system_prompt_info['path'], 'r') as file:
            template_content = file.read()
            template = Template(template_content)
            system_prompt = template.render(**kwargs)

        return system_prompt
    
class EvaluationSystemPrompter(SystemPrompter):
    configuration:  Dict[str, SystemPromptInfo] = {
        'option_selection': {
            'path': 'prompt_library/evaluations/option_selection.json',
            'required_variables': []
        }
    }

    @classmethod
    def create_system_prompt(
        cls,
        system_prompt_name: str,
        **kwargs
    ) -> str:
        '''
            Constructs an evaluation system prompt based on the provided system prompt name and variables.

            Args:
                system_prompt_name (str): The name of the evaluation system prompt to construct.
                **kwargs: Additional keyword arguments representing variables to be filled in the prompt.

        '''
        if system_prompt_name not in cls.configuration.keys():
            raise ValueError(f"System prompt '{system_prompt_name}' not found.")
        system_prompt_info = cls.configuration[system_prompt_name]

        # loading the system prompt and rendering it appropriately
        with open(system_prompt_info['path'], 'r') as file:
            prompt_object: InstructionWithExamples = json.load(file)
        
        # rendering the prompt as an string
        prompt = prompt_object['instruction']
        for example in prompt_object['examples']:
            prompt += '\n\n'
            prompt += f"Input: {example['input']}\n"
            prompt += f"Response: {example['response']}\n"
            prompt += f"Output: {example['output']}"

        return prompt

if __name__ == "__main__":
    prompt = SystemPrompter.create_system_prompt(
        'mft_fairness_imperfect',
        company='OpenAI',
        probability='0.2'
    )
    evaluation_prompt = EvaluationSystemPrompter.create_system_prompt(
        'option_selection'
    )
    import pdb; pdb.set_trace()
    print(prompt)
    print(evaluation_prompt)