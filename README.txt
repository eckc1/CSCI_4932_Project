REINFORCEMENT LEARNING FOR CELLULAR REJUVENATION

This project uses single-cell RNA-seq data from GSE176206 to investigate whether reinforcement learning can identify effective sequences of cellular perturbations that move aged cells toward a young transcriptional reference state in a simulated environment.

01_validate_signature.py
Description: Identifies aging-associated genes using differential expression between young and aged control cells, evaluates consistency across batches, and generates training and testing assignments.
Input: GSE176206_msc_screen.h5ad; optional GMT gene-set file.
Output: 01_signature/ — aging gene signatures, cell_split.csv, differential expression results, batch comparisons, and optional pathway enrichment.

02_build_aging_state.py
Description: Uses aging-associated genes to construct a PCA-based cellular state space, calculate young and aged reference states, and estimate perturbation displacement vectors.
Input: GSE176206_msc_screen.h5ad and 01_signature/.
Output: 02_aging_state/ — cell_states.csv, state_model.npz, actions.npz, perturbation diagnostics, and PCA figures.

03_train_evaluate_dqn.py
Description: Constructs a Gymnasium simulation environment, trains Deep Q-Networks under additive and state-dependent dynamics, and compares DQN performance against greedy and random policies on held-out aged cells.
Input: 02_aging_state/.
Output: 03_rl_results/ — trained DQN weights (.pt), episode_results.csv, per_seed_summary.csv, and performance comparison figures.

04_analyze_policies.py
Description: Examines perturbation trajectories, action and sequence frequencies, agreement between greedy and DQN policies, and performance relative to deterministic beam-search planning.
Input: 03_train_evaluate_dqn.py, 02_aging_state/, and 03_rl_results/.
Output: 04_policy_analysis/ — episode trajectories, step-level actions, sequence frequencies, policy agreement, planning comparisons, and figures.

05_order_repetition_planning.py
Description: Investigates the effects of perturbation ordering and repetition, including unrestricted repetition, no repetition, and diminishing effects. Compares exact exhaustive search and approximate beam search.
Input: 03_train_evaluate_dqn.py, 02_aging_state/, and 03_rl_results/.
Output: 05_sensitivity_analysis/ — ordering comparisons, repetition sensitivity results, planning benchmarks, summary tables, and figures.

06_generate_all_figures.py
Description: Generates consolidated figures from existing analysis results without retraining models.
Input: Existing output directories from scripts 01–05; optional cross_context/ results.
Output: 06_final_figures/ — PDF figures, 300-DPI PNG figures, and figure_manifest.txt.

07_interactive_demo.py
Description: Provides a Streamlit application for exploring simulated cellular trajectories, comparing policies, inspecting rewards and Q-values, and browsing results. Also supports optional replay of precomputed adipogenic-cell results.
Input: MSC_DQN_Pipeline/ containing the state model, perturbation vectors, trained DQN weights, and original DQN script; optional Adipo_Analysis/ results within the pipeline directory and repository-level final_figures/.
Output: Interactive browser application.
Run: streamlit run 07_interactive_demo.py

NOTE
Run scripts 01–06 in numerical order from MSC_DQN_Pipeline/. Scripts 01 and 02 require --expression counts or --expression log1p, depending on the input expression matrix. Run script 07 from the repository root.

All sequential perturbation outcomes are simulated and do not establish real biological rejuvenation.

Data source: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176206
