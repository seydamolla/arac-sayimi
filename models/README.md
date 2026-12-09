# İnce ayarlı araç modeli

`arac-sayimi-ince-ayar.pt` dosyası YOLO11n ağırlıkları üzerinden 14 tur ince ayarla üretildi. Eğitimde 246 görüntü, doğrulamada 44 görüntü kullanıldı. Eğitim otomobil, bisiklet, motosiklet, ayakta kullanılan e-scooter, otobüs ve kamyon etiketlerini kapsıyor.

Eğitimden tamamen ayrı tutulan iki RPTU kaydından alınan karelerde, %15 güven eşiğinde ve kutuların en az %50 örtüşmesi koşuluyla şu sonuçlar elde edildi:

| Sınıf | Eşleşen kutu | Etiketli kutu |
|---|---:|---:|
| E-scooter | 14 | 26 |
| Bisikletli | 17 | 45 |

Bunlar iki kayıttaki kutu tespit sonuçlarıdır. Aynı kişi videonun birden çok karesinde görünebilir. Geçiş sayısını değerlendirmek için video boyunca takip olayları karşılaştırılır.

Sabit çizgiyle yapılan takip testinde model bir e-scooter geçişini kaçırdı. Üç bisiklet geçişinden birini bisiklet, ikisini e-scooter olarak kaydetti. Otomobil ve kamyon klibinde yakın araç takip ayarı ile 9 gerçek geçişin 2’sini kaydetti. Aynı klipte hazır YOLO11n ve yakın araç takip ayarı 9 geçiş kaydetti. Bu nedenle bu ağırlıklar deneme amaçlıdır. Trafik demosunda hazır modeli kullan.

## Veri kaynakları

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) başlangıç ağırlıkları ve [lisans bilgisi](https://www.ultralytics.com/license)
- [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) ve [COCO 2017](https://cocodataset.org/#download) kutu etiketleri
- [UniqueData Electric Scooters Tracking](https://huggingface.co/datasets/UniqueData/electric-scooters-tracking) kayıt 01 ve 02 eğitim, 03 doğrulama
- [RPTU Detection of the Intention of Cyclists](https://eit.rptu.de/en/jem/research/datasets/detection) kayıt 0, 3, 6, 26, 45, 46, 49, 53, 63 eğitim, 50 ve 69 ayrı video testi
