import cv2
import numpy as np
import matplotlib.pyplot as plt
import urllib.request

def url_to_image(url):
    """Pobiera obraz z URL i konwertuje go na format OpenCV (NumPy array)."""
    try:
        # Ustawiamy nagłówek User-Agent, aby udawać przeglądarkę
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        # Tworzymy obiekt Request z URL-em i naszymi nagłówkami
        req = urllib.request.Request(url, headers=headers)
        
        # Otwieramy URL używając naszego obiektu Request
        resp = urllib.request.urlopen(req)
        # --- KONIEC POPRAWKI ---
        
        # Odczytaj obraz jako tablicę bajtów
        image_data = np.asarray(bytearray(resp.read()), dtype="uint8")
        
        # Zdekoduj obraz w kolorze (BGR)
        image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        
        if image is None:
            raise Exception("Nie można było zdekodować obrazu.")
            
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image_rgb
        
    except Exception as e:
        print(f"Błąd podczas wczytywania obrazu: {e}")
        return None

#Wczytać obraz rastrowy zdalny
image_url = "https://upload.wikimedia.org/wikipedia/en/7/7d/Lenna_%28test_image%29.png"
print(f"Krok 1: Wczytywanie obrazu z URL: {image_url}")
original_image = url_to_image(image_url)

if original_image is not None:
    print(f"Wczytano obraz o wymiarach: {original_image.shape}")

    #Wyświetlamy obraz (oryginalny) z użyciem matplotlib
    print("Krok 2: Wyświetlanie oryginalnego obrazu...")
    plt.figure(figsize=(6, 6))
    plt.imshow(original_image)
    plt.title("Krok 2: Oryginalny obraz")
    plt.axis('off')
    plt.show()

    #Zmieniamy rozdzielczość (o 50%) i zmieniamy na grayscale (cv2)
    print("Krok 3: Zmiana rozdzielczości i konwersja do skali szarości...")
    
    # Zmniejszenie o 50%
    new_width = int(original_image.shape[1] * 0.5)
    new_height = int(original_image.shape[0] * 0.5)
    dim = (new_width, new_height)
    
    #Używamy cv2.resize. Interpolacja INTER_AREA jest dobra do zmniejszania.
    resized_image = cv2.resize(original_image, dim, interpolation=cv2.INTER_AREA)
    
    # Konwersja do skali szarości (z użyciem cv2)
    gray_image = cv2.cvtColor(resized_image, cv2.COLOR_RGB2GRAY)
    
    print(f"Nowe wymiary obrazu: {gray_image.shape}")

    #Obracamy obraz o 90 stopni
    print("Krok 4: Obracanie obrazu o 90 stopni...")
    rotated_image = cv2.rotate(gray_image, cv2.ROTATE_90_CLOCKWISE)

    #Wyświetlamy obraz wynikowy
    print("Krok 5: Wyświetlanie obrazu wynikowego...")
    plt.figure(figsize=(6, 6))
    # Dla obrazów w skali szarości dodajemy mapę kolorów 'gray'
    plt.imshow(rotated_image, cmap='gray')
    plt.title("Krok 5: Obraz wynikowy (50%, Grayscale, Obrót 90°)")
    plt.axis('off')
    plt.show()

    #Wyświetlamy macierz obrazu (tablica liczb)
    print("\n" + "="*30)
    print("Krok 6: Macierz obrazu wynikowego (tablica liczb)")
    print("="*30)
    # Wyświetli tablicę NumPy. Dla dużych obrazów może być skrócona.
    print(rotated_image)
    print(f"\nTyp danych macierzy: {rotated_image.dtype}")
    print(f"Wymiary macierzy: {rotated_image.shape}")

else:
    print("Nie udało się wczytać obrazu, skrypt nie może kontynuować.")