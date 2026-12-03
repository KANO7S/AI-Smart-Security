import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from security_core import RegisteredUser, UserRegistry


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class StubFaceRecognizer:
    def __init__(self, users: list[RegisteredUser], threshold: float) -> None:
        self.users = users
        self.threshold = threshold
        self.last_match_name: str | None = None


class StubCamera:
    def __init__(self) -> None:
        self.is_open = False
        self.open_calls = 0
        self.read_calls = 0
        self.close_calls = 0

    def open(self, camera_index: int) -> None:
        self.open_calls += 1
        self.is_open = True

    def read(self) -> np.ndarray:
        if not self.is_open:
            raise RuntimeError("Camera is closed")
        self.read_calls += 1
        return np.zeros((48, 64, 3), dtype=np.uint8)

    def close(self) -> None:
        self.close_calls += 1
        self.is_open = False


class StubArduino:
    is_connected = False

    def disconnect(self) -> None:
        pass


class FaceRecognitionUiTests(unittest.TestCase):
    def test_face_toggle_can_activate_without_registered_users(self) -> None:
        with (
            patch.object(UserRegistry, "list_users", return_value=[]),
            patch("security_core.FaceRecognizer", StubFaceRecognizer),
        ):
            app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
            self.assertFalse(app.exception, app.exception)
            self.assertFalse(app.toggle(key="face_toggle").disabled)

            app.toggle(key="face_toggle").set_value(True).run()

        self.assertFalse(app.exception, app.exception)
        self.assertTrue(app.session_state["face_enabled"])

    def test_registration_page_and_add_button_do_not_start_camera(self) -> None:
        with (
            patch.object(UserRegistry, "list_users", return_value=[]),
            patch("security_core.CameraController", StubCamera),
            patch("security_core.ArduinoController", StubArduino),
        ):
            app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
            self.assertFalse(app.exception, app.exception)
            app.segmented_control(key="page_navigation").set_value(
                "Gestion des utilisateurs"
            ).run()
            self.assertFalse(app.exception, app.exception)
            camera = app.session_state["camera"]
            self.assertEqual(camera.open_calls, 0)
            self.assertEqual(camera.read_calls, 0)

            app.button(key="add_user_button").click().run()

        self.assertFalse(app.exception, app.exception)
        self.assertTrue(app.session_state["registration_form_open"])
        self.assertEqual(camera.open_calls, 0)
        self.assertEqual(camera.read_calls, 0)
        self.assertIsNotNone(app.button(key="registration_start_camera_button"))

    def test_registration_camera_capture_retake_and_cancel(self) -> None:
        with (
            patch.object(UserRegistry, "list_users", return_value=[]),
            patch("security_core.CameraController", StubCamera),
            patch("security_core.ArduinoController", StubArduino),
        ):
            app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
            app.segmented_control(key="page_navigation").set_value(
                "Gestion des utilisateurs"
            ).run()
            app.button(key="add_user_button").click().run()
            camera = app.session_state["camera"]
            self.assertEqual(camera.open_calls, 0)

            app.button(key="registration_start_camera_button").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertEqual(camera.open_calls, 1)
            self.assertGreater(camera.read_calls, 0)

            app.text_input(key="registration_name").set_value("Alice").run()
            app.button(key="registration_capture_button").click().run()
            self.assertFalse(app.exception, app.exception)
            self.assertIsNotNone(app.session_state["registration_captured_frame"])

            app.button(key="registration_retake_button").click().run()
            self.assertIsNone(app.session_state["registration_captured_frame"])
            app.button(key="registration_capture_button").click().run()
            self.assertIsNotNone(app.session_state["registration_captured_frame"])

            app.button(key="registration_cancel_button").click().run()

        self.assertFalse(app.exception, app.exception)
        self.assertFalse(app.session_state["registration_form_open"])
        self.assertFalse(camera.is_open)
        self.assertEqual(camera.close_calls, 1)

    def test_successful_registration_releases_registration_camera(self) -> None:
        user = RegisteredUser("test-user", "Alice", Path("alice.jpg"))
        with (
            patch.object(UserRegistry, "list_users", return_value=[]),
            patch.object(UserRegistry, "register", return_value=user),
            patch("security_core.CameraController", StubCamera),
            patch("security_core.ArduinoController", StubArduino),
        ):
            app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
            app.segmented_control(key="page_navigation").set_value(
                "Gestion des utilisateurs"
            ).run()
            app.button(key="add_user_button").click().run()
            camera = app.session_state["camera"]
            app.button(key="registration_start_camera_button").click().run()
            app.text_input(key="registration_name").set_value("Alice").run()
            app.button(key="registration_capture_button").click().run()
            app.button(key="registration_save_button").click().run()

        self.assertFalse(app.exception, app.exception)
        self.assertFalse(app.session_state["registration_form_open"])
        self.assertFalse(camera.is_open)
        self.assertEqual(camera.close_calls, 1)
        self.assertEqual(app.session_state["capture_message"], "Visage enregistré : Alice.")

    def test_leaving_user_management_releases_registration_camera(self) -> None:
        with (
            patch.object(UserRegistry, "list_users", return_value=[]),
            patch("security_core.CameraController", StubCamera),
            patch("security_core.ArduinoController", StubArduino),
        ):
            app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
            app.segmented_control(key="page_navigation").set_value(
                "Gestion des utilisateurs"
            ).run()
            app.button(key="add_user_button").click().run()
            app.button(key="registration_start_camera_button").click().run()
            camera = app.session_state["camera"]

            app.segmented_control(key="page_navigation").set_value(
                "Tableau de bord"
            ).run()

        self.assertFalse(app.exception, app.exception)
        self.assertFalse(app.session_state["registration_form_open"])
        self.assertFalse(camera.is_open)
        self.assertEqual(camera.close_calls, 1)

    def test_face_toggle_can_activate_with_a_registered_user(self) -> None:
        users = [RegisteredUser("test-user", "Alice", Path("alice.jpg"))]
        with (
            patch.object(UserRegistry, "list_users", return_value=users),
            patch("security_core.FaceRecognizer", StubFaceRecognizer),
        ):
            app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
            self.assertFalse(app.exception, app.exception)
            self.assertFalse(app.toggle(key="face_toggle").disabled)

            app.toggle(key="face_toggle").set_value(True).run()

        self.assertFalse(app.exception, app.exception)
        self.assertTrue(app.session_state["face_enabled"])
