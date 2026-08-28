import json
import unittest

from budgetrag.environment.actions import AnswerAction, SearchAction, serialize_action
from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.training.sft_schema import (
    CanonicalSFTTrajectory,
    SFTSource,
    SFTSplit,
    canonical_sft_trajectory_from_payload,
)
from budgetrag.trajectories.schema import Trajectory


class CanonicalSFTTrajectoryTest(unittest.TestCase):
    def setUp(self) -> None:
        document = build_document_record(
            "Ed Wood",
            ["Ed Wood was an American filmmaker."],
        )
        self.index = BM25Index([document])
        self.source = SFTSource(
            sample_id="train-sample-001",
            split=SFTSplit.TRAIN,
            builder="heuristic_gold_v1",
            data_revision="hotpotqa-revision",
            prompt_version="react_agent_v1",
        )

    def build_search_answer_trajectory(self) -> Trajectory:
        trajectory = Trajectory(
            sample_id=self.source.sample_id,
            top_k=1,
            initial_state=EpisodeState.start(
                "Who was Ed Wood?",
                max_search_calls=1,
            ),
        )
        search_text = serialize_action(SearchAction("Ed Wood filmmaker"))
        search_step = step_from_text(
            trajectory.current_state,
            search_text,
            self.index,
            top_k=trajectory.top_k,
        )
        trajectory = trajectory.append(search_step)
        assert search_step.observation is not None
        evidence_id = sorted(search_step.observation.evidence_ids)[0]
        answer_text = serialize_action(
            AnswerAction("An American filmmaker", (evidence_id,))
        )
        answer_step = step_from_text(
            trajectory.current_state,
            answer_text,
            self.index,
            top_k=trajectory.top_k,
        )
        return trajectory.append(answer_step)

    def test_wraps_valid_trajectory_with_traceable_source(self) -> None:
        wrapped = CanonicalSFTTrajectory(
            source=self.source,
            trajectory=self.build_search_answer_trajectory(),
        )

        payload = wrapped.to_payload()
        self.assertTrue(wrapped.trajectory_id.startswith("sfttraj:v1:"))
        self.assertEqual(len(wrapped.trajectory_id.removeprefix("sfttraj:v1:")), 64)
        self.assertEqual(payload["source"]["split"], "train")  # type: ignore[index]
        self.assertEqual(
            payload["trajectory"]["sample_id"],  # type: ignore[index]
            self.source.sample_id,
        )

    def test_id_and_json_are_deterministic_and_content_addressed(self) -> None:
        trajectory = self.build_search_answer_trajectory()
        first = CanonicalSFTTrajectory(self.source, trajectory)
        second = CanonicalSFTTrajectory(self.source, trajectory)
        changed_source = SFTSource(
            sample_id=self.source.sample_id,
            split=SFTSplit.TRAIN,
            builder="heuristic_gold_v2",
            data_revision=self.source.data_revision,
            prompt_version=self.source.prompt_version,
        )
        changed = CanonicalSFTTrajectory(changed_source, trajectory)

        self.assertEqual(first.trajectory_id, second.trajectory_id)
        self.assertEqual(first.to_json(), second.to_json())
        self.assertNotEqual(first.trajectory_id, changed.trajectory_id)

    def test_strict_payload_round_trip_and_tamper_detection(self) -> None:
        original = CanonicalSFTTrajectory(
            self.source,
            self.build_search_answer_trajectory(),
        )
        rebuilt = canonical_sft_trajectory_from_payload(
            json.loads(original.to_json())
        )
        self.assertEqual(rebuilt, original)

        payload = json.loads(original.to_json())
        payload["source"]["builder"] = "tampered"
        with self.assertRaisesRegex(ValueError, "trajectory_id does not match"):
            canonical_sft_trajectory_from_payload(payload)

    def test_rejects_disallowed_split_and_unknown_fields(self) -> None:
        original = CanonicalSFTTrajectory(
            self.source,
            self.build_search_answer_trajectory(),
        )
        payload = json.loads(original.to_json())
        payload["source"]["split"] = "debug"
        with self.assertRaisesRegex(ValueError, "split is not allowed"):
            canonical_sft_trajectory_from_payload(payload)

        payload = json.loads(original.to_json())
        payload["future_field"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unexpected"):
            canonical_sft_trajectory_from_payload(payload)

    def test_rejects_source_and_trajectory_sample_id_mismatch(self) -> None:
        mismatched_source = SFTSource(
            sample_id="another-sample",
            split=SFTSplit.TRAIN,
            builder=self.source.builder,
            data_revision=self.source.data_revision,
            prompt_version=self.source.prompt_version,
        )

        with self.assertRaisesRegex(ValueError, "sample_id must match"):
            CanonicalSFTTrajectory(
                mismatched_source,
                self.build_search_answer_trajectory(),
            )

    def test_accepts_direct_answer_as_valid_zero_search_demonstration(self) -> None:
        trajectory = Trajectory(
            sample_id=self.source.sample_id,
            top_k=1,
            initial_state=EpisodeState.start(
                "What is two plus three?",
                max_search_calls=1,
            ),
        )
        answer_text = serialize_action(AnswerAction("5", ()))
        answer_step = step_from_text(
            trajectory.current_state,
            answer_text,
            self.index,
            top_k=trajectory.top_k,
        )

        wrapped = CanonicalSFTTrajectory(
            self.source,
            trajectory.append(answer_step),
        )

        self.assertEqual(wrapped.trajectory.current_state.search_calls_used, 0)

    def test_rejects_active_failed_and_noncanonical_trajectories(self) -> None:
        active = Trajectory(
            sample_id=self.source.sample_id,
            top_k=1,
            initial_state=EpisodeState.start("Question", max_search_calls=1),
        )
        with self.assertRaisesRegex(ValueError, "at least one step"):
            CanonicalSFTTrajectory(self.source, active)

        invalid_step = step_from_text(
            active.current_state,
            "not JSON",
            self.index,
            top_k=active.top_k,
        )
        with self.assertRaisesRegex(ValueError, "terminate with ANSWERED"):
            CanonicalSFTTrajectory(self.source, active.append(invalid_step))

        pretty_answer = json.dumps(
            {"action": "answer", "answer": "Guess", "evidence": []}
        )
        answer_step = step_from_text(
            active.current_state,
            pretty_answer,
            self.index,
            top_k=active.top_k,
        )
        with self.assertRaisesRegex(ValueError, "not canonical action JSON"):
            CanonicalSFTTrajectory(self.source, active.append(answer_step))


if __name__ == "__main__":
    unittest.main()
