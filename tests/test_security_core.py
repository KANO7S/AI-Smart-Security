import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from security_core import FaceRecognizer, UserRegistry, authorized_led_count


class FakeFaceDetector:
    def __init__(self, faces: np.ndarray) -> None:
        self.faces = faces

    def setInputSize(self, _size: tuple[int, int]) -> None:
        pass

    def detect(self, _frame: np.ndarray) -> tuple[None, np.ndarray]:
        return None, self.faces


class FakeFaceModel:
    def alignCrop(self, _frame: np.ndarray, face: np.ndarray) -> int:
        return int(face[0])

    def feature(self, aligned_face: int) -> int:
        return aligned_face

    def match(self, registered_feature: int, face_feature: int, _method: int) -> float:
        scores = {
            (1, 10): 0.92,
            (2, 10): 0.25,
            (1, 20): 0.28,
            (2, 20): 0.91,
            (1, 40): 0.20,
            (2, 40): 0.31,
        }
        return scores[(registered_feature, face_feature)]


def face_box(x: int, confidence: float = 0.99) -> list[float]:
    return [x, 10, 20, 20] + [0.0] * 10 + [confidence]


class FaceAuthorizationTests(unittest.TestCase):
    def make_recognizer(
        self,
        boxes: list[list[float]],
        user_features: list[tuple[str, int]] | None = None,
    ) -> FaceRecognizer:
        recognizer = FaceRecognizer.__new__(FaceRecognizer)
        recognizer._threshold = 0.4
        recognizer._detector = FakeFaceDetector(np.array(boxes, dtype=np.float32))
        recognizer._recognizer = FakeFaceModel()
        recognizer._user_features = (
            [("Alice", 1), ("Bob", 2)]
            if user_features is None
            else user_features
        )
        recognizer.last_match_name = None
        return recognizer

    def test_known_face_is_authorized_and_named(self) -> None:
        recognizer = self.make_recognizer([face_box(10)])

        with patch("security_core.cv2.putText") as put_text:
            frame, authorized, score = recognizer.process(
                np.zeros((80, 80, 3), dtype=np.uint8)
            )

        self.assertIs(authorized, True)
        self.assertEqual(recognizer.last_match_name, "Alice")
        self.assertAlmostEqual(score or 0, 0.92)
        self.assertTupleEqual(tuple(frame[15, 10]), (0, 190, 75))
        self.assertIn("Alice", put_text.call_args.args[1])

    def test_second_registered_user_is_recognized_by_name(self) -> None:
        recognizer = self.make_recognizer([face_box(20)])

        _, authorized, score = recognizer.process(
            np.zeros((80, 80, 3), dtype=np.uint8)
        )

        self.assertIs(authorized, True)
        self.assertEqual(recognizer.last_match_name, "Bob")
        self.assertAlmostEqual(score or 0, 0.91)

    def test_unknown_face_is_never_assigned_a_registered_name(self) -> None:
        recognizer = self.make_recognizer([face_box(40)])

        with patch("security_core.cv2.putText") as put_text:
            frame, authorized, _ = recognizer.process(
                np.zeros((80, 80, 3), dtype=np.uint8)
            )

        self.assertIs(authorized, False)
        self.assertIsNone(recognizer.last_match_name)
        self.assertTupleEqual(tuple(frame[15, 40]), (0, 0, 255))
        self.assertIn("Visage non reconnu", put_text.call_args.args[1])
        self.assertEqual(
            authorized_led_count(True, authorized is True, True, True, 3),
            0,
        )

    def test_low_confidence_face_is_not_classified_as_unknown(self) -> None:
        recognizer = self.make_recognizer([face_box(40, confidence=0.79)])

        with patch("security_core.cv2.rectangle") as rectangle:
            frame, authorized, score = recognizer.process(
                np.zeros((80, 80, 3), dtype=np.uint8)
            )

        self.assertIsNone(authorized)
        self.assertIsNone(score)
        self.assertIsNone(recognizer.last_match_name)
        rectangle.assert_not_called()
        self.assertFalse(frame.any())

    def test_empty_registry_still_detects_each_face_as_unrecognized(self) -> None:
        detector = FakeFaceDetector(
            np.array([face_box(10), face_box(40)], dtype=np.float32)
        )
        with (
            patch("security_core.Path.is_file", return_value=True),
            patch.object(cv2.FaceDetectorYN, "create", return_value=detector),
            patch.object(
                cv2.FaceRecognizerSF, "create", return_value=FakeFaceModel()
            ),
            patch("security_core.cv2.putText") as put_text,
        ):
            recognizer = FaceRecognizer(users=[])
            frame, authorized, score = recognizer.process(
                np.zeros((80, 80, 3), dtype=np.uint8)
            )

        self.assertIs(authorized, False)
        self.assertIsNone(score)
        self.assertIsNone(recognizer.last_match_name)
        self.assertTupleEqual(tuple(frame[15, 10]), (0, 0, 255))
        self.assertTupleEqual(tuple(frame[15, 40]), (0, 0, 255))
        self.assertEqual(
            [call.args[1] for call in put_text.call_args_list],
            ["Visage non reconnu", "Visage non reconnu"],
        )

    def test_unknown_face_denies_frame_with_an_authorized_person(self) -> None:
        recognizer = self.make_recognizer([face_box(10), face_box(40)])

        with patch("security_core.cv2.putText") as put_text:
            frame, authorized, _ = recognizer.process(
                np.zeros((80, 80, 3), dtype=np.uint8)
            )

        self.assertIs(authorized, False)
        self.assertIsNone(recognizer.last_match_name)
        self.assertTupleEqual(tuple(frame[15, 10]), (0, 190, 75))
        self.assertTupleEqual(tuple(frame[15, 40]), (0, 0, 255))
        self.assertEqual(
            [call.args[1].split(" (", 1)[0] for call in put_text.call_args_list],
            ["Alice", "Visage non reconnu"],
        )

    def test_led_commands_require_an_authorized_face_and_detected_hand(self) -> None:
        self.assertEqual(
            authorized_led_count(True, True, True, True, 3),
            3,
        )
        self.assertEqual(
            authorized_led_count(True, False, True, True, 3),
            0,
        )
        self.assertEqual(
            authorized_led_count(True, True, True, False, 3),
            0,
        )


class UserRegistryTests(unittest.TestCase):
    def test_registering_user_does_not_overwrite_legacy_owner_image(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            owner_path = root / "owner.jpg"
            original_owner_bytes = b"existing owner image"
            owner_path.write_bytes(original_owner_bytes)
            registry = UserRegistry(
                registry_path=root / "registered_users" / "users.json",
                owner_path=owner_path,
                detection_model_path=root / "yunet.onnx",
            )
            registry._validate_face = lambda _frame: None
            frame = np.zeros((32, 32, 3), dtype=np.uint8)

            registered = registry.register("Alice", frame)

            self.assertNotEqual(registered.image_path, owner_path)
            self.assertEqual(owner_path.read_bytes(), original_owner_bytes)
            self.assertEqual(
                [user.name for user in registry.list_users()],
                ["Propriétaire historique", "Alice"],
            )
            with self.assertRaises(ValueError):
                registry.register("alice", frame)
            self.assertEqual(owner_path.read_bytes(), original_owner_bytes)

    def test_users_can_be_renamed_without_replacing_their_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            registry = UserRegistry(
                registry_path=root / "registered_users" / "users.json",
                owner_path=root / "owner.jpg",
                detection_model_path=root / "yunet.onnx",
            )
            registry._validate_face = lambda _frame: None
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            alice = registry.register("Alice", frame)
            registry.register("Bob", frame)

            renamed = registry.rename(alice.user_id, "Alicia")

            self.assertEqual(renamed.name, "Alicia")
            self.assertTrue(renamed.image_path.is_file())
            self.assertEqual(
                [user.name for user in registry.list_users()],
                ["Alicia", "Bob"],
            )
            with self.assertRaises(ValueError):
                registry.rename(alice.user_id, " Bob ")
            with self.assertRaises(ValueError):
                registry.rename(alice.user_id, " ")

    def test_delete_removes_user_image_and_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            owner_path = root / "owner.jpg"
            owner_path.write_bytes(b"existing legacy image")
            registry = UserRegistry(
                registry_path=root / "registered_users" / "users.json",
                owner_path=owner_path,
                detection_model_path=root / "yunet.onnx",
            )
            registry._validate_face = lambda _frame: None
            user = registry.register("Alice", np.zeros((32, 32, 3), dtype=np.uint8))

            registry.delete(user.user_id)

            self.assertFalse(user.image_path.exists())
            self.assertEqual(
                [entry.name for entry in registry.list_users()],
                ["Propriétaire historique"],
            )

    def test_deleting_legacy_owner_keeps_owner_image_without_reimporting_user(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            owner_path = root / "owner.jpg"
            owner_path.write_bytes(b"legacy owner image")
            registry = UserRegistry(
                registry_path=root / "registered_users" / "users.json",
                owner_path=owner_path,
                detection_model_path=root / "yunet.onnx",
            )

            legacy_owner = registry.list_users()[0]
            registry.delete(legacy_owner.user_id)

            self.assertEqual(owner_path.read_bytes(), b"legacy owner image")
            self.assertEqual(registry.list_users(), [])

    def test_first_registration_keeps_owner_jpg_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            owner_path = root / "owner.jpg"
            registry = UserRegistry(
                registry_path=root / "registered_users" / "users.json",
                owner_path=owner_path,
                detection_model_path=root / "yunet.onnx",
            )
            registry._validate_face = lambda _frame: None
            frame = np.zeros((32, 32, 3), dtype=np.uint8)

            registered = registry.register("Alice", frame)

            self.assertEqual(registered.image_path, owner_path)
            self.assertTrue(cv2.imread(str(owner_path)) is not None)
            self.assertEqual([user.name for user in registry.list_users()], ["Alice"])


if __name__ == "__main__":
    unittest.main()
