from unittest.mock import Mock

import wandb

from supermimic.utils.wandb_artifacts import log_model_artifact


def test_disabled_run_skips_artifacts(monkeypatch):
  api, artifact = Mock(), Mock()
  monkeypatch.setattr(wandb, "run", Mock(disabled=True))
  monkeypatch.setattr(wandb, "Artifact", artifact)
  monkeypatch.setattr(wandb, "Api", api)

  log_model_artifact(["actor.pt"])

  artifact.assert_not_called()
  api.assert_not_called()


def test_offline_run_records_locally_without_querying_server(monkeypatch):
  api, artifact = Mock(), Mock()
  run = Mock(disabled=False, offline=True, id="local")
  monkeypatch.setattr(wandb, "run", run)
  monkeypatch.setattr(wandb, "Artifact", artifact)
  monkeypatch.setattr(wandb, "Api", api)

  log_model_artifact(["actor.pt"])

  artifact.return_value.add_file.assert_called_once_with("actor.pt")
  run.log_artifact.assert_called_once_with(artifact.return_value)
  api.assert_not_called()
