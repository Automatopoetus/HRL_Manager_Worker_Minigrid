import optuna
from optuna.trial import TrialState

study = optuna.load_study(
    study_name="sb3_minigrid_ppo",
    storage="sqlite:///optuna_minigrid.db",
)

states = {}
for t in study.trials:
    states[t.state] = states.get(t.state, 0) + 1

print("Trials by state:")
for k, v in states.items():
    print(f"  {k}: {v}")

print("\nAll trials:")
for t in study.trials:
    print(f"Trial {t.number} | state={t.state} | value={t.value} | params={t.params}")

complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])
print("\nComplete trials:", len(complete_trials))
