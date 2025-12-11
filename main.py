import requests
import numpy as np
import cv2
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt

PHOTO_URL = "https://pixabay.com/get/ge3d2ae73508a60cc2a317d7e0ab1e16f246be4e9f4a0913168dd6133217ffb75b13531458ac46e7ffedc8dd3a69aaa19_640.jpg"

def format_plot(title):
    plt.title(title)
    plt.xlabel('Poziom Jasności (0-255)')
    plt.ylabel('Liczba Pikseli')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

def format_img(y_position, z_position, position, img, title):
    plt.subplot(y_position, z_position, position)
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')

def display_histogram(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    R, G, B = cv2.split(img)
    hist_gray = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist_r = cv2.calcHist([R], [0], None, [256], [0, 256])
    hist_g = cv2.calcHist([G], [0], None, [256], [0, 256])
    hist_b = cv2.calcHist([B], [0], None, [256], [0, 256])

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.plot(hist_gray, color='black')
    format_plot('Histogram Ogólny (Skala Szarości)')

    plt.subplot(1, 2, 2)
    plt.plot(hist_b, color='blue', label='Niebieski (B)')
    plt.plot(hist_g, color='green', label='Zielony (G)')
    plt.plot(hist_r, color='red', label='Czerwony (R)')
    format_plot('Histogramy Kanałów RGB')
    
    plt.tight_layout()
    plt.show()

def evaluate_quality(img, shadow_threshold=10, highlight_threshold=10, clip_percentage=0.01):
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    total_pixels = img.shape[0] * img.shape[1]
    
    shadow_clip_count = np.sum(hist[:shadow_threshold])
    shadow_clip_percent = (shadow_clip_count / total_pixels) * 100

    highlight_clip_count = np.sum(hist[256 - highlight_threshold:])
    highlight_clip_percent = (highlight_clip_count / total_pixels) * 100
    
    intensity_levels = np.arange(256)
    weighted_sum = np.sum(hist * intensity_levels)
    exposure_centroid = weighted_sum / total_pixels if total_pixels > 0 else 0

    quality_score = 100
    feedback = []
    clip_threshold_val = clip_percentage * 100
    
    if shadow_clip_percent > clip_threshold_val:
        quality_score -= 20
        feedback.append(f"Wada: **Obcięcie Cieni** ({shadow_clip_percent:.2f}% pikseli jest zbyt ciemnych).")
        
    if highlight_clip_percent > clip_threshold_val:
        quality_score -= 20
        feedback.append(f"Wada: **Obcięcie Świateł** ({highlight_clip_percent:.2f}% pikseli jest zbyt jasnych).")

    optimal_centroid = 128
    deviation = abs(exposure_centroid - optimal_centroid)
    
    if deviation > 40: 
        quality_score -= 15
        if exposure_centroid < 100:
            feedback.append(f"Wada: **Zbyt Ciemna Ekspozycja** (Środek: {exposure_centroid:.2f}).")
        else: 
            feedback.append(f"Wada: **Zbyt Jasna Ekspozycja** (Środek: {exposure_centroid:.2f}).")
            
    elif deviation > 20:
        quality_score -= 5
        feedback.append(f"Uwaga: Ekspozycja jest nieco przesunięta (Środek: {exposure_centroid:.2f}).")

    quality_score = max(0, quality_score) 

    if quality_score == 100:
        final_assessment = "Bardzo dobra jakość."
    elif quality_score >= 80:
        final_assessment = "Dobra jakość, drobne uwagi."
    elif quality_score >= 60:
        final_assessment = "**Średnia jakość. Wymaga poprawy.**"
    else:
        final_assessment = "**Niska jakość. Obraz jest wadliwy.**"
        
    print("\n--- Ocena Jakości Zdjęcia (na podstawie Histogramu) ---")
    print(f"Ocena końcowa: {quality_score}/100 - {final_assessment}")
    if feedback:
        print("Szczegóły:")
        for line in feedback:
            print(f"- {line}")
    else:
        print("- Histogram dobrze zbalansowany, bez znaczących wad.")
        
    is_defective = quality_score < 80
    
    return is_defective

def enhance_image(img, is_defective):
    
    if not is_defective:
        print("\n--- Poprawa Jakości ---")
        print("Obraz został oceniony jako wystarczająco dobry, pomijam korekcję.")
        return None

    print("\n--- Poprawa Jakości ---")
    print("Obraz wadliwy. Stosowanie adaptacyjnego wyrównywania histogramu (CLAHE)...")
    
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    
    enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    plt.figure(figsize=(10, 5))
    format_img(1, 2, 1, img, 'Oryginał')
    format_img(1, 2, 2, enhanced_img, 'Poprawiony')
    
    plt.show()
    print("\n--- Ponowna Ocena Poprawionego Obrazu ---")
    evaluate_quality(enhanced_img)
    
    return enhanced_img

if __name__ == "__main__":
    try:
        print(f"Pobieranie zdjęcia z: {PHOTO_URL}")
    
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        response = requests.get(PHOTO_URL, headers=headers)
        response.raise_for_status() 

        image_array = np.frombuffer(response.content, np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Nie udało się zdekodować obrazu. Sprawdź poprawność URL.")
    
    except Exception as e:
        print(f"Wystąpił błąd podczas wczytywania zdjęcia: {e}")
        exit()

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    display_histogram(img_rgb)
    is_defective = evaluate_quality(img_rgb)
    enhanced_image = enhance_image(img_rgb, is_defective)