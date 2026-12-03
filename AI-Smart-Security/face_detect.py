import cv2 as cv

img = cv.imread("group_of_people.jpg")
cv.imshow('old', img)
gray= cv.cvtColor(img, cv.COLOR_BGR2GRAY)
cv.imshow('gray image', gray)
har_cascade= cv.CascadeClassifier('har_face.xml')
faces_react = har_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=1)
print(f"the number of faces found is = {len(faces_react)}")
for (x,y,w,h) in faces_react:
    cv.rectangle(img, (x,y), (x+w, y+h), (0,255,0), thickness= 1)
    cv.imshow('face image', img)
cv.waitKey(0)
cv.destroyAllWindows()