# İnce ayarlı araç modeli

`arac-sayimi-ince-ayar.pt` dosyası YOLO11n ağırlıkları üzerinden 14 tur ince ayarla üretildi. Eğitimde 246 görüntü, doğrulamada 44 görüntü kullanıldı. Eğitim otomobil, bisiklet, motosiklet, ayakta kullanılan e-scooter, otobüs ve kamyon etiketlerini kapsıyor.

Eğitimden tamamen ayrı tutulan iki RPTU kaydından alınan karelerde eşleşme için %15 güven eşiği ve en az %50 kutu örtüşmesi kullanıldı.

| Sınıf | Eşleşen kutu | Etiketli kutu |
|---|---:|---:|
| E-scooter | 14 | 26 |
| Bisikletli | 17 | 45 |

Bunlar iki kayıttaki kutu tespit sonuçlarıdır. Aynı kişi videonun birden çok karesinde görünebilir. Geçiş sayısını değerlendirmek için video boyunca takip olayları karşılaştırılır.

Tüm sınıfların açık olduğu takip testinde model bir e-scooter geçişini kaçırdı. Üç bisiklet geçişinden birini bisiklet, ikisini e-scooter olarak kaydetti. Trafik klibinde yakın araç takip ayarıyla 9 gerçek geçişin 2’sini kaydetti. Aynı klipte hazır YOLO11n ve yakın araç takip ayarı 9 geçiş kaydetti. Trafik demosunda hazır modeli kullan.

## E-scooter demosu

Yalnızca e-scooter sınıfını açık tutan ayarla, eğitimde kullanılmayan RPTU 56 numaralı kayıtta **1/1** geçiş sayıldı. RPTU 50 numaralı kayıtta çizgi görüntü genişliğinin %50’sindeyken sayım **0/1**, scooter’ın daha net görüldüğü %65 konumunda **1/1** oldu. Bu küçük testte çizgi konumu sonucu etkiledi. [RPTU 56 numaralı ham kayıt](https://seafile.rlp.net/d/696507fe440947e594ac/files/?p=%2FRecordings%2Frecording56.avi&dl=1)

Ham kaydı repo klasörüne `recording56.avi` adıyla kaydettikten sonra CMD komutu aşağıdaki gibidir.

```cmd
.venv\Scripts\python.exe app.py count --video recording56.avi --weights models\arac-sayimi-ince-ayar.pt --line 0.50 0.06 0.50 0.90 --only e-scooter --tracker configs\bytetrack-scooter-deneysel.yaml --conf 0.025 --output runs\scooter-demo.mp4
```

## Veri kaynakları

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) başlangıç ağırlıkları ve [lisans bilgisi](https://www.ultralytics.com/license)
- [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) ve [COCO 2017](https://cocodataset.org/#download) kutu etiketleri
- [UniqueData Electric Scooters Tracking](https://huggingface.co/datasets/UniqueData/electric-scooters-tracking) kayıt 01 ve 02 eğitim, 03 doğrulama
- [RPTU Detection of the Intention of Cyclists](https://eit.rptu.de/en/jem/research/datasets/detection) kayıt 0, 3, 6, 26, 45, 46, 49, 53, 63 eğitim, 50, 56 ve 69 ayrı video testi
