import cv2
import imutils

cam = cv2.VideoCapture(0)   # use 0 (change to 1 if external cam)

firstFrame = None
area = 3000  # increased area to avoid false detection

while True:
    ret, img = cam.read()
    if not ret:
        break

    text = "Normal"

    # resize
    img = imutils.resize(img, width=500)

    # grayscale + blur
    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gaussianImg = cv2.GaussianBlur(grayImg, (21, 21), 0)

    # first frame capture
    if firstFrame is None:
        firstFrame = gaussianImg
        continue

    # frame difference
    imgDiff = cv2.absdiff(firstFrame, gaussianImg)

    # threshold (less sensitivity)
    threshImg = cv2.threshold(imgDiff, 40, 255, cv2.THRESH_BINARY)[1]

    # dilation
    threshImg = cv2.dilate(threshImg, None, iterations=2)

    # contours
    cnts = cv2.findContours(threshImg.copy(), cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    for c in cnts:
        if cv2.contourArea(c) < area:
            continue

        (x, y, w, h) = cv2.boundingRect(c)
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        text = "Moving Object Detected"

    print(text)

    # display text
    cv2.putText(img, text, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("CameraFeed", img)

    # update first frame only when no motion (important)
    if text == "Normal":
        firstFrame = gaussianImg

    key = cv2.waitKey(10)
    if key == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()