from fcntl import F_ADD_SEALS

#


import cv2
# import mediapipe as mp
# import time
#
# class FaceMeshDetector():
#     def __init__(self, staticMode=False, maxFaces=2, minDetectionCon=0.5, minTrackCon=0.5):
#         self.staticMode = staticMode
#         self.maxFaces = maxFaces
#         self.minDetectionCon = minDetectionCon
#         self.minTrackingCon = minTrackCon
#
#         self.mpDraw = mp.solutions.drawing_utils
#         self.mpFaceMesh = mp.solutions.face_mesh
#         # self.faceMesh = self.mpFaceMesh.FaceMesh(self.staticMode, self.maxFaces, self.minDetectionCon, self.minTrackingCon)
#         self.faceMesh = self.mpFaceMesh.FaceMesh(
#             static_image_mode=self.staticMode,
#             max_num_faces=self.maxFaces,
#             min_detection_confidence=self.minDetectionCon,
#             min_tracking_confidence=self.minTrackingCon
#         )
#
#         self.drawSpec = self.mpDraw.DrawingSpec(thickness=1, circle_radius=1)
#
#     def findFaceMesh(self, img, draw=True):
#         self.imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#         self.results = self.faceMesh.process(self.imgRGB)  # Fixed: changed self.imgRGB to imgRGB
#         faces = []
#         if self.results.multi_face_landmarks:
#             for faceLms in self.results.multi_face_landmarks:
#                 if draw:
#                     self.mpDraw.draw_landmarks(
#                         img,
#                         faceLms,
#                         self.mpFaceMesh.FACEMESH_TESSELATION,
#                         self.drawSpec,
#                         self.drawSpec
#                     )
#                 face = []
#                 for id, lm in enumerate(faceLms.landmark):
#                     ih, iw, ic = img.shape
#                     x, y = int(lm.x*iw), int(lm.y*ih)
#                     cv2.putText(img, str(id), (x,y), cv2.FONT_HERSHEY_PLAIN, 0.7, (0, 255, 0), 1)
#                     # print(id, x,y)
#                     face.append([x,y])
#                 faces.append(face)
#
#         return img, faces
#
#
# def main():
#     cap = cv2.VideoCapture(0)
#     pTime = 0
#     detector = FaceMeshDetector()
#     while True:
#         success, img = cap.read()
#         img = detector.findFaceMesh(img)
#         cTime = time.time()
#         fps = 1/(cTime-pTime)
#         pTime = cTime
#         cv2.putText(img, f'FPS {int(fps)}', (20, 70), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)
#         cv2.imshow("Image", img)
#         cv2.waitKey(1)
# if __name__ == "__main__":
#     main()


import cv2
import mediapipe as mp
import time

class FaceMeshDetector:
    def __init__(self, staticMode=False, maxFaces=2, minDetectionCon=0.5, minTrackCon=0.5):
        self.staticMode = staticMode
        self.maxFaces = maxFaces
        self.minDetectionCon = minDetectionCon
        self.minTrackingCon = minTrackCon

        self.mpDraw = mp.solutions.drawing_utils
        self.mpFaceMesh = mp.solutions.face_mesh
        self.faceMesh = self.mpFaceMesh.FaceMesh(
            static_image_mode=self.staticMode,
            max_num_faces=self.maxFaces,
            min_detection_confidence=self.minDetectionCon,
            min_tracking_confidence=self.minTrackingCon
        )

        self.drawSpec = self.mpDraw.DrawingSpec(thickness=1, circle_radius=1)

    def findFaceMesh(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.faceMesh.process(imgRGB)
        faces = []

        if results.multi_face_landmarks:
            for faceLms in results.multi_face_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(
                        img,
                        faceLms,
                        self.mpFaceMesh.FACEMESH_TESSELATION,
                        self.drawSpec,
                        self.drawSpec
                    )
                face = []
                ih, iw, ic = img.shape
                for id, lm in enumerate(faceLms.landmark):
                    x, y = int(lm.x * iw), int(lm.y * ih)
                    cv2.putText(img, str(id), (x, y),
                                cv2.FONT_HERSHEY_PLAIN, 0.7, (0, 255, 0), 1)
                    face.append([x, y])
                faces.append(face)

        return img, faces


def main():
    cap = cv2.VideoCapture(0)
    pTime = 0
    detector = FaceMeshDetector()

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to capture image from camera.")
            break

        img, faces = detector.findFaceMesh(img)  # ✅ Correct unpacking

        # FPS Calculation
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, f'FPS: {int(fps)}', (20, 70),
                    cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)

        cv2.imshow("Face Mesh", img)

        # Exit on ESC or 'q'
        key = cv2.waitKey(1)
        if key == 27 or key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
