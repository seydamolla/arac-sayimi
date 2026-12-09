# Videodan araç sayımı

YOLO11 araçları tespit eder, ByteTrack kareler arasında takip numarası verir. Sayaç, takip edilen aracın kutusunun alt orta noktası çizgiyi geçtiğinde bir olay kaydeder. Aynı model ve renkteki iki araç, takipçiden iki ayrı numara aldığında iki ayrı geçiş olarak kaydedilir.

## Web paneli

Windows CMD’de, Python 3.12 kurulu bir bilgisayarda:

```cmd
git clone https://github.com/seydamolla/arac-sayimi.git
cd arac-sayimi
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe web_panel.py --open
```

Daha sonra siteyi açmak için son komut yeterli. Panel [bu bilgisayarda](http://127.0.0.1:8765/) çalışır. Analiz sırasında terminali açık bırak. İlk çalıştırmada YOLO11n ağırlığı indirilir. Gerekirse [ağırlık dosyasını](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt) indirip `models/yolo11n.pt` olarak kaydet.

**Video yükle** ile kendi videonu seç. Çizgiyi otomatik yerleştirebilir veya elle ayarlayabilirsin. Analiz tamamlanınca videoyu oynat. Sayaç takip kayıtlarının zamanına göre ilerler. İşlenmiş video ve CSV panelden indirilebilir. Elektrikli scooter için ince ayarlı ağırlık depoda `models/arac-sayimi-ince-ayar.pt` konumunda bulunur.

Girişteki kısa trafik görüntüsü [German Korb / Pexels](https://www.pexels.com/video/road-systems-in-montreal-canada-for-traffic-management-of-motor-vehicles-3727445/) kaydından hazırlanmıştır. [Pexels lisansı](https://www.pexels.com/license/)

## 1. Kurulum

Python 3.11 veya 3.12 ile repo klasöründe çalıştır.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux ve macOS’ta ilk komut `python3 -m venv .venv`, sonraki komutlarda Python yolu `.venv/bin/python` olur. NVIDIA GPU ile eğitim yapacaksan donanımına uygun CUDA destekli PyTorch paketini kur ve eğitimde `--device 0` kullan. `--device cpu` işlemciyi seçer. [PyTorch kurulumu](https://pytorch.org/get-started/locally/)

## 2. Veri seti

**Kurulumu hızlıca denemek için** aşağıdaki komut repodaki `data/sources` arşivlerinden eğitim ve doğrulama verisi hazırlar. E-scooter için bir kayıt eğitimde, başka bir kayıt doğrulamada kullanılır. Bu küçük set, eğitim akışını denemek içindir. [Veri kaynakları ve lisanslar](data/sources/README.md)

```powershell
.\.venv\Scripts\python.exe prepare_data.py
```

**Sunum için** daha çeşitli örnekler içeren SDL Urban Mobility v3’ü Roboflow hesabından **YOLOv11 ZIP** olarak indir. Hazırlama komutu fotoğraf kopyalarını kaynak dosya adına göre birlikte tutarak eğitim ve doğrulama bölümleri oluşturur. `cyclist` sınıfı bisiklet geçişi olarak sayılır. SUV otomobille, teslimat aracı kamyonla birlikte gruplanır. [SDL Urban Mobility v3](https://universe.roboflow.com/tiago-tamagusko/sdl-urban-mobility-dataset-crcy8/dataset/3)

```powershell
.\.venv\Scripts\python.exe prepare_data.py --archive "SDL-v3.zip" --output data/sdl
```

Sınıf ve kutu adetleri hazırlama sonunda `veri_ozeti.json` dosyasına yazılır. Başka bir makinede hazırlanan klasörü taşırken `data.yaml`, `images` ve `labels` dosyalarını birlikte taşı.

## 3. Eğit

```powershell
.\.venv\Scripts\python.exe app.py train --device cpu --epochs 1
.\.venv\Scripts\python.exe app.py train --data data/sdl/data.yaml --device cpu --epochs 20
```

İlk satır küçük veri setiyle bir denemedir. İkinci satır SDL veri setini kullanır. Eğitim bittiğinde terminalde yazan eğitim klasöründen `weights/best.pt` dosyasını al. Birden fazla çalışma varsa Ultralytics `egitim2` gibi numaralı klasörler oluşturur. Ağırlıklar ilk eğitimde indirilir. Önceden indirilmiş bir başlangıç dosyası için `--weights "dosya.pt"` kullanılabilir.

## 4. Videoda say

Başlangıç için Roboflow’un ham trafik klibi otomobil sayımına uygun. Bisiklet ve e-scooter testi için RPTU’nun etiketli kayıtları kullanılabilir. Bu test videolarını eğitim görüntülerinden ayrı tut. [Ham trafik videosu](https://media.roboflow.com/supervision/video-examples/vehicles.mp4) · [RPTU bisiklet ve e-scooter kayıtları](https://eit.rptu.de/en/jem/research/datasets/detection)

```powershell
.\.venv\Scripts\python.exe app.py count --video "vehicles.mp4" --weights "runs/egitim/weights/best.pt" --line 0.08 0.58 0.92 0.58 --output "runs/demo.mp4"
```

`--line x1 y1 x2 y2` çizgi uçlarını görüntünün genişliğine ve yüksekliğine oranla belirtir. Örnekte çizgi görüntünün %58 yüksekliğinde. Kendi videonda çizgiyi geçişlerin net göründüğü yere ayarla. Bir takip numarası video boyunca en fazla bir defa sayılır. Çizginin iki yönü CSV’de ayrı yazar.

Eğitim sürerken, sayım komutundaki `--weights` değerini `yolo11n.pt` yaparak standart araç sınıflarıyla otomobil demosu yapılabilir. E-scooter’ın ayrı sınıf olarak sayılması için e-scooter etiketiyle eğitilmiş ağırlıklar gerekir.

Öndeki araç arkadaki aracı kısmen kapatıyorsa takip ayarını `--tracker configs/bytetrack-yakin-arac.yaml --conf 0.05` ile deneyebilirsin. Trafik klibinde hazır YOLO11n ile bu ayar, aynı çizgide elle sayılan 9 geçişin tamamını yakaladı. Varsayılan ayarla 8 geçiş kaydedilmişti.

E-scooter etiketleriyle eğitilen deneme ağırlığı ve sınıf bazında test sonuçları [model klasöründe](models/README.md). Trafik demosu için hazır `yolo11n.pt` ve yukarıdaki takip ayarını kullan.

Çıktılar çizgi ve kutuları gösteren sessiz MP4, geçiş zamanlarını ve takip numaralarını içeren CSV ve sınıf toplamlarını içeren JSON dosyasıdır. Sunumda, elle saydığın geçişleri CSV’deki olaylarla karşılaştır. Birbirini tamamen örten araçlar ya da takip numarasının değişmesi sayım hatasına yol açabilir.
