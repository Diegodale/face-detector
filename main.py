import cv2
import os

# Percorso base dove tieni le immagini
base_path = r"C:\Users\diego\corso python\GIT\face-detector"

# Chiedi solo il nome del file (senza estensione)
nome = input("Inserisci il nome del file (senza estensione): ")

# Estensione fissa (puoi cambiarla)
est = ".jpg"

# Costruisci il percorso completo
path = os.path.join(base_path, nome + est)

print("Carico:", path)

# Carica il classificatore Haar Cascade (incluso in OpenCV)
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

# Carica l'immagine
img = cv2.imread(path)

if img is None:
    print("Errore: immagine non trovata")
    exit()

# Converti in scala di grigi (necessario per Haar Cascade)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Rileva le facce
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print(f"Trovate {len(faces)} facce")

# Disegna i rettangoli
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Mostra il risultato
cv2.imshow("Rilevamento facce", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
