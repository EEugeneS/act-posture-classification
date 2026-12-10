from ray.tune.search.optuna import OptunaSearch


class SeededOptunaSearch(OptunaSearch):
    """Wait for all prescribed measurements before asking for adaptive trials."""

    def suggest(self, trial_id):
        count = len(self._points_to_evaluate)
        if trial_id not in self._ot_trials and len(self._ot_trials) == count:
            if len(self._completed_trials) < count:
                return None
            if any(self._ot_study.trials[t.number].value is None for t in self._ot_trials.values()):
                # A preset exhausted its retries. Don't start a different study by accident.
                return self.FINISHED
        return super().suggest(trial_id)
