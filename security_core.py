"""Reusable camera, recognition, hand-detection, and Arduino services."""

from pathlib import Path
from dataclasses import dataclass
import json
import time
from typing import Any, Sequence
from uuid import uuid4

import cv2


PROJECT_DIR = Path(__file__).resolve().parent
OWNER_IMAGE = PROJECT_DIR / "owner.jpg"
USER_DATABASE_DIR = PROJECT_DIR / "registered_users"
USER_REGISTRY_FILE = USER_DATABASE_DIR / "users.json"
FACE_DETECTION_MODEL = PROJECT_DIR / "face_detection_yunet_2023mar.onnx"
FACE_RECOGNITION_MODEL = PROJECT_DIR / "face_recognition_sface_2021dec.onnx"
HAND_MODEL = PROJECT_DIR / "hand_landmarker.task"

COSINE_THRESHOLD = 0.40
FACE_DETECTION_CONFIDENCE_THRESHOLD = 0.8
FINGER_TIPS = (8, 12, 16, 20)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class RegisteredUser:
    user_id: str
    name: str
    image_path: Path


class UserRegistry:
    def __init__(
        self,
        registry_path: Path = USER_REGISTRY_FILE,
        owner_path: Path = OWNER_IMAGE,
        detection_model_path: Path = FACE_DETECTION_MODEL,
    ) -> None:
        self._registry_path = registry_path
        self._users_dir = registry_path.parent
        self._owner_path = owner_path
        self._detection_model_path = detection_model_path
        self._legacy_owner_disabled = False

    def list_users(self) -> list[RegisteredUser]:
        users: list[RegisteredUser] = []
        self._legacy_owner_disabled = False
        if self._registry_path.is_file():
            try:
                data = json.loads(self._registry_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise RuntimeError("Le registre des utilisateurs est illisible.") from error
            if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("users"), list):
                raise RuntimeError("Le format du registre des utilisateurs est invalide.")
            owner_disabled = data.get("legacy_owner_disabled", False)
            if not isinstance(owner_disabled, bool):
                raise RuntimeError("Le format du registre des utilisateurs est invalide.")
            self._legacy_owner_disabled = owner_disabled

            for entry in data["users"]:
                if not isinstance(entry, dict):
                    raise RuntimeError("Une entrée du registre des utilisateurs est invalide.")
                user_id = entry.get("id")
                name = entry.get("name")
                image_name = entry.get("image")
                if (
                    not isinstance(user_id, str)
                    or not user_id
                    or not isinstance(name, str)
                    or not name.strip()
                    or not isinstance(image_name, str)
                    or not image_name
                    or Path(image_name).name != image_name
                ):
                    raise RuntimeError("Une entrée du registre des utilisateurs est invalide.")

                image_path = (
                    self._owner_path
                    if image_name == self._owner_path.name
                    else self._users_dir / image_name
                )
                if not image_path.is_file():
                    raise FileNotFoundError(f"Image enregistrée introuvable : {image_name}")
                users.append(RegisteredUser(user_id, name.strip(), image_path))

        self._validate_users(users)
        if not self._legacy_owner_disabled and self._owner_path.is_file() and not any(
            user.image_path.resolve() == self._owner_path.resolve() for user in users
        ):
            users.insert(
                0,
                RegisteredUser(
                    "legacy-owner",
                    "Propriétaire historique",
                    self._owner_path,
                ),
            )
        return users

    def register(self, name: str, frame: Any) -> RegisteredUser:
        normalized_name = self._normalize_name(name)

        users = self.list_users()
        if any(user.name.casefold() == normalized_name.casefold() for user in users):
            raise ValueError("Ce nom est déjà enregistré.")
        self._validate_face(frame)

        is_owner_image = not self._owner_path.exists() and not users
        if is_owner_image:
            image_path = self._owner_path
            user_id = "owner"
        else:
            self._users_dir.mkdir(parents=True, exist_ok=True)
            user_id = uuid4().hex
            image_path = self._users_dir / f"{user_id}.jpg"
        success, encoded_image = cv2.imencode(".jpg", frame)
        if not success:
            raise RuntimeError("La photo n’a pas pu être encodée au format JPEG.")
        image_bytes = encoded_image.tobytes()
        image_created = False
        try:
            while True:
                try:
                    with image_path.open("xb") as image_file:
                        image_created = True
                        if image_file.write(image_bytes) != len(image_bytes):
                            raise OSError("Écriture incomplète de l’image.")
                    break
                except FileExistsError:
                    if is_owner_image:
                        raise RuntimeError(
                            "owner.jpg existe déjà ; l’image n’a pas été modifiée."
                        )
                    user_id = uuid4().hex
                    image_path = self._users_dir / f"{user_id}.jpg"
        except OSError as error:
            if image_created and image_path.exists():
                image_path.unlink()
            raise RuntimeError("La photo n’a pas pu être enregistrée.") from error

        registered_user = RegisteredUser(user_id, normalized_name, image_path)
        try:
            self._write_users([*users, registered_user])
        except RuntimeError:
            if image_path.exists():
                image_path.unlink()
            raise
        return registered_user

    def rename(self, user_id: str, name: str) -> RegisteredUser:
        normalized_name = self._normalize_name(name)
        users = self.list_users()
        user = next((entry for entry in users if entry.user_id == user_id), None)
        if user is None:
            raise ValueError("Utilisateur introuvable.")
        if any(
            entry.user_id != user_id
            and entry.name.casefold() == normalized_name.casefold()
            for entry in users
        ):
            raise ValueError("Ce nom est déjà enregistré.")

        renamed_user = RegisteredUser(user.user_id, normalized_name, user.image_path)
        self._write_users(
            [
                renamed_user if entry.user_id == user_id else entry
                for entry in users
            ]
        )
        return renamed_user

    def delete(self, user_id: str) -> None:
        users = self.list_users()
        user = next((entry for entry in users if entry.user_id == user_id), None)
        if user is None:
            raise ValueError("Utilisateur introuvable.")

        is_legacy_owner_image = (
            user.image_path.resolve() == self._owner_path.resolve()
        )
        remaining_users = [entry for entry in users if entry.user_id != user_id]
        self._write_users(
            remaining_users,
            legacy_owner_disabled=(
                self._legacy_owner_disabled or is_legacy_owner_image
            ),
        )
        if not is_legacy_owner_image:
            try:
                user.image_path.unlink()
            except OSError as error:
                raise RuntimeError(
                    "L’utilisateur a été supprimé, mais sa photo n’a pas pu être effacée."
                ) from error

    @staticmethod
    def _normalize_name(name: str) -> str:
        if not isinstance(name, str):
            raise ValueError("Saisissez le nom de la personne.")
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("Saisissez le nom de la personne.")
        if len(normalized_name) > 80:
            raise ValueError("Le nom ne peut pas dépasser 80 caractères.")
        return normalized_name

    def _validate_face(self, frame: Any) -> None:
        if not self._detection_model_path.is_file():
            raise FileNotFoundError(f"Modèle facial introuvable : {self._detection_model_path.name}")
        if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
            raise ValueError("Aucune image de caméra disponible pour l’enregistrement.")

        height, width = frame.shape[:2]
        detector = cv2.FaceDetectorYN.create(
            str(self._detection_model_path),
            "",
            (320, 320),
            0.8,
            0.3,
            5000,
        )
        detector.setInputSize((width, height))
        _, faces = detector.detect(frame)
        if faces is None or len(faces) == 0:
            raise ValueError("Aucun visage détecté. Réessayez avec un meilleur éclairage.")
        if len(faces) > 1:
            raise ValueError("Une seule personne doit apparaître dans l’image.")

    def _write_users(
        self,
        users: Sequence[RegisteredUser],
        legacy_owner_disabled: bool | None = None,
    ) -> None:
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1,
            "users": [
                {
                    "id": user.user_id,
                    "name": user.name,
                    "image": user.image_path.name,
                }
                for user in users
            ],
        }
        if legacy_owner_disabled is None:
            legacy_owner_disabled = self._legacy_owner_disabled
        if legacy_owner_disabled:
            data["legacy_owner_disabled"] = True
        temporary_path = self._registry_path.with_name(
            f".{self._registry_path.name}.{uuid4().hex}.tmp"
        )
        try:
            temporary_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary_path.replace(self._registry_path)
        except OSError as error:
            if temporary_path.exists():
                temporary_path.unlink()
            raise RuntimeError("Le registre des utilisateurs n’a pas pu être enregistré.") from error

    @staticmethod
    def _validate_users(users: Sequence[RegisteredUser]) -> None:
        user_ids: set[str] = set()
        names: set[str] = set()
        for user in users:
            normalized_name = user.name.casefold()
            if user.user_id in user_ids or normalized_name in names:
                raise RuntimeError("Le registre contient des noms ou identifiants en double.")
            user_ids.add(user.user_id)
            names.add(normalized_name)


class CameraController:
    def __init__(self) -> None:
        self._capture: cv2.VideoCapture | None = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def open(self, camera_index: int) -> None:
        self.close()
        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Impossible d'ouvrir la caméra {camera_index}. "
                "Vérifiez qu'elle est branchée et qu'aucune autre application ne l'utilise."
            )
        self._capture = capture

    def read(self) -> Any:
        if not self.is_open:
            raise RuntimeError("La caméra n'est pas démarrée.")
        success, frame = self._capture.read()
        if not success or frame is None:
            raise RuntimeError("La caméra n'a pas fourni d'image.")
        return cv2.flip(frame, 1)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class FaceRecognizer:
    def __init__(
        self,
        owner_path: Path = OWNER_IMAGE,
        users: Sequence[RegisteredUser] | None = None,
        threshold: float = COSINE_THRESHOLD,
    ) -> None:
        for model_path in (FACE_DETECTION_MODEL, FACE_RECOGNITION_MODEL):
            if not model_path.is_file():
                raise FileNotFoundError(f"Modèle facial introuvable : {model_path.name}")
        if users is None:
            users = (
                [RegisteredUser("owner", "Propriétaire historique", owner_path)]
                if owner_path.is_file()
                else []
            )
        self.set_threshold(threshold)

        self._detector = cv2.FaceDetectorYN.create(
            str(FACE_DETECTION_MODEL),
            "",
            (320, 320),
            FACE_DETECTION_CONFIDENCE_THRESHOLD,
            0.3,
            5000,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(FACE_RECOGNITION_MODEL), "")
        self._user_features: list[tuple[str, Any]] = []

        for user in users:
            image = cv2.imread(str(user.image_path))
            if image is None:
                raise RuntimeError(f"L’image de {user.name} ne peut pas être lue.")
            self._detector.setInputSize((image.shape[1], image.shape[0]))
            _, faces = self._detector.detect(image)
            if faces is None or len(faces) == 0:
                raise RuntimeError(f"Aucun visage détecté dans l’image de {user.name}.")
            aligned = self._recognizer.alignCrop(image, faces[0])
            self._user_features.append((user.name, self._recognizer.feature(aligned)))
        self.last_match_name: str | None = None

    @property
    def threshold(self) -> float:
        return self._threshold

    def set_threshold(self, threshold: float) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("Le seuil de reconnaissance doit être compris entre 0 et 1.")
        self._threshold = float(threshold)

    def process(self, frame: Any) -> tuple[Any, bool | None, float | None]:
        height, width = frame.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(frame)
        if faces is None or len(faces) == 0:
            self.last_match_name = None
            return frame, None, None

        faces = [
            face
            for face in faces
            if float(face[-1]) >= FACE_DETECTION_CONFIDENCE_THRESHOLD
        ]
        if not faces:
            self.last_match_name = None
            return frame, None, None

        contains_unknown = False
        authorized_names: list[str] = []
        best_score: float | None = None
        for face in faces:
            x, y, face_width, face_height = map(int, face[:4])
            name: str | None = None
            score: float | None = None
            if self._user_features:
                aligned = self._recognizer.alignCrop(frame, face)
                feature = self._recognizer.feature(aligned)
                name, score = max(
                    (
                        (
                            registered_name,
                            float(
                                self._recognizer.match(
                                    registered_feature,
                                    feature,
                                    cv2.FaceRecognizerSF_FR_COSINE,
                                )
                            ),
                        )
                        for registered_name, registered_feature in self._user_features
                    ),
                    key=lambda match: match[1],
                )
            matched = (
                name is not None
                and score is not None
                and score >= self._threshold
            )
            if matched and name is not None:
                authorized_names.append(name)
            else:
                contains_unknown = True
            if score is not None and (best_score is None or score > best_score):
                best_score = score

            color = (0, 190, 75) if matched else (0, 0, 255)
            label = name if matched and name is not None else "Visage non reconnu"
            label_text = (
                f"{label} ({score:.2f})"
                if matched and score is not None
                else label
            )
            cv2.rectangle(
                frame, (x, y), (x + face_width, y + face_height), color, 2
            )
            cv2.putText(
                frame,
                label_text,
                (x, max(y - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )
        authorized = not contains_unknown
        self.last_match_name = (
            ", ".join(dict.fromkeys(authorized_names)) if authorized else None
        )
        return frame, authorized, best_score


class HandDetector:
    def __init__(self, model_path: Path = HAND_MODEL) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"Modèle de détection de main introuvable : {model_path.name}")

        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self._detector = vision.HandLandmarker.create_from_options(options)

    def process(self, frame: Any) -> tuple[Any, int, bool]:
        import mediapipe as mp

        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._detector.detect(image)
        if not result.hand_landmarks:
            return frame, 0, False

        landmarks = result.hand_landmarks[0]
        finger_count = sum(
            landmarks[tip].y < landmarks[tip - 2].y for tip in FINGER_TIPS
        )
        for start, end in HAND_CONNECTIONS:
            start_point = (int(landmarks[start].x * width), int(landmarks[start].y * height))
            end_point = (int(landmarks[end].x * width), int(landmarks[end].y * height))
            cv2.line(frame, start_point, end_point, (255, 255, 255), 2)
        for landmark in landmarks:
            point = (int(landmark.x * width), int(landmark.y * height))
            cv2.circle(frame, point, 4, (0, 190, 75), -1)
        cv2.putText(
            frame,
            f"{finger_count} doigt(s) levé(s)",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 190, 75),
            2,
        )
        return frame, finger_count, True

    def close(self) -> None:
        self._detector.close()


class ArduinoController:
    def __init__(self) -> None:
        self._connection: Any = None
        self._led_count = 0

    @property
    def is_connected(self) -> bool:
        return self._connection is not None and self._connection.is_open

    @property
    def led_states(self) -> tuple[bool, bool, bool, bool]:
        return tuple(index < self._led_count for index in range(4))

    def connect(self, port: str = "COM3", baud_rate: int = 9600) -> None:
        if self.is_connected:
            self.disconnect()

        import serial

        self._connection = serial.Serial(port, baud_rate, timeout=1)
        self._led_count = 0
        time.sleep(2)

    def send_led_count(self, count: int) -> None:
        if not 0 <= count <= 4:
            raise ValueError("Le nombre de DEL doit être compris entre 0 et 4.")
        if not self.is_connected:
            raise RuntimeError("Arduino n'est pas connecté.")
        try:
            self._connection.write(str(count).encode("ascii"))
        except OSError as write_error:
            connection = self._connection
            self._connection = None
            self._led_count = 0
            try:
                connection.close()
            except OSError as close_error:
                raise RuntimeError(
                    f"Échec de l'écriture série ({write_error}) et de la fermeture "
                    f"de la connexion ({close_error})."
                ) from write_error
            raise
        self._led_count = count

    def disconnect(self) -> None:
        if self._connection is None:
            return
        connection = self._connection
        self._connection = None
        try:
            if connection.is_open:
                connection.write(b"0")
        finally:
            connection.close()
            self._led_count = 0


def save_owner_image(frame: Any, owner_path: Path = OWNER_IMAGE) -> None:
    if not cv2.imwrite(str(owner_path), frame):
        raise RuntimeError(
            f"La photo n'a pas pu être enregistrée dans {owner_path.name}."
        )


def authorized_led_count(
    face_recognition_enabled: bool,
    face_authorized: bool,
    hand_detection_enabled: bool,
    hand_detected: bool,
    finger_count: int,
) -> int:
    if not 0 <= finger_count <= 4:
        raise ValueError("Le nombre de doigts doit être compris entre 0 et 4.")
    if (
        face_recognition_enabled
        and face_authorized
        and hand_detection_enabled
        and hand_detected
    ):
        return finger_count
    return 0
