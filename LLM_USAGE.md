LLM Usage Disclosure
Log

* Project architecture, repository structure, module design, implementation strategy, algorithm selection, and experimental methodology: designed and developed by me.
* collect/config.py: implemented by me; Claude Code assisted with identifying minor bugs, syntax issues, and configuration-related troubleshooting.
* collect/answers.py: implemented by me; Claude Code assisted with reviewing edge cases and identifying potential bugs in answer extraction and normalization.
* collect/load_data.py: implemented by me; Claude Code assisted with debugging dataset parsing and data-loading issues.
* collect/clients.py: implemented by me; Claude Code assisted with troubleshooting API integration, request handling, and minor implementation issues.
* collect/run_collect.py and collect/pilot.py: implemented by me; Claude Code assisted with debugging collection workflows and identifying potential runtime issues.
* collect/cache.py and collect/limits.py: implemented by me; Claude Code assisted with reviewing caching behavior, retry logic, and rate-limit handling.
* collect/make_splits.py and collect/embed.py: implemented by me; Claude Code assisted with identifying minor bugs and validating implementation behavior.
* env/table.py and env/cascade_env.py: implemented by me; Claude Code assisted with debugging environment transitions, action masking, termination conditions, and reward calculations.
* agents/baselines.py, agents/oracle.py, agents/linucb.py, agents/ddqn.py, and agents/ppo.py: implemented by me; Claude Code assisted with identifying implementation bugs, syntax issues, and debugging algorithm behavior.
* experiments/evaluate.py, experiments/sweep.py, experiments/plot_pareto.py, and experiments/capacity_check.py: implemented by me; Claude Code assisted with troubleshooting evaluation workflows and experiment execution.
* tests/: test cases and validation strategy developed by me; Claude Code assisted with identifying edge cases and debugging failing tests.
* poster/ and report/: research content, experimental interpretation, and presentation materials prepared by me; Claude Code assisted with minor formatting and implementation issues.

Claude Code was used as a supplementary programming assistant, primarily for debugging, syntax checking, and troubleshooting. All implementation decisions, experimental methodology, and interpretation of results were under my direction and responsibility.


