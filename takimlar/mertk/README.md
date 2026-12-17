# SigmaFOD-TileNPU

Havacılık pist ve apronlarında mikro yabancı cisim hasarını (FOD) önlemek amacıyla 1080p kamera akışını 2×2 örtüşmeli dilimlere bölerek T3 Gemstone O1'in iki C75x-MMA NPU çekirdeğinde eşzamanlı işleyen ve kart üstü 9-eksen IMU eğim-homografisiyle milimetrik cisimlerin yer koordinatlarını çıkaran uçta yapay zekâ (Edge AI) görev bilgisayarı.

## Problem ve kullanım senaryosu

Hava aracı ve İHA pistlerinde kalan milimetrik cıvata, somun, pul ve emniyet telleri (FOD — Foreign Object Debris) motor hasarına, lastik kesilmesine ve kırım riskine yol açar. Standart tek-kare (416×416) nesne tespiti modelleri 1920×1080 pist görüntüsünü küçülttüğünde 2 metre mesafedeki M6 bir somun 4–6 piksele düşerek görünmez olur.

Bu uygulamanın bulut veya harici bilgisayar yerine doğrudan **T3 Gemstone O1** üzerinde (uçta) çalışmasının temel gerekçeleri şunlardır:
- **Bant genişliği ve gecikme kısıtı:** Pist tarayan İHA veya otonom apron aracından sıkıştırmasız 1080p görüntü akışını kablosuz hatla buluta aktarmak yüksek gecikme ve kopma riski taşır; uçta çıkarım ile milisaniyeler içinde yerel uyarı üretilir.
- **Çevrimdışı operasyon güvenilirliği:** Açık pist ve saha koşullarında hücresel/Wi-Fi bağlantısına bağımlı olmadan deterministik gerçek zamanlı çalışma sağlanır.
- **Sensör senkronizasyonu:** Kart üstü yerleşik `ICM-20948` 9-eksen SPI IMU verisi kamera karesiyle aynı donanım üzerinde anlık eşleştirilerek eğim kompanzasyonlu `(X_cm, Y_cm)` konum kestirimi yapılır.

## Donanım düzeneği

- **Ana Kart:** T3 Gemstone O1 (TI AM67A / J722S — 4× Cortex-A53, 2× C75x+MMAv2 toplam 4 TOPS NPU)
- **Kamera:** USB 3.0 1080p UVC Kamera (`MJPG`, `/dev/video0`)
- **Ataletsel Sensör:** Kart üstü yerleşik `ICM-20948` 9-eksen SPI IMU (`/dev/spidev0.3`)
- **Görsel Çıktı ve Uyarı:** T3 Gemstone O1 tam boy HDMI çıkışı ve kart üstü durum LED'leri (`/sys/class/leds/GREEN`, `/sys/class/leds/RED`)

*(Fiziksel düzenek fotoğrafı Cuma günü kart çekimi sonrası `docs/duzenek.jpg` olarak eklenecektir.)*

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai` 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır.

```bash
# Kurulum (sistemdeki t3-onnxruntime korunur; yalnizca ek hafif paketler kurulur)
pip install -r requirements.txt

# Canli uygulamayi calistirma (USB kamera + yerlesik IMU + LED + HDMI/FB)
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/live_demo.py --model-dir model --camera 0'

# test-seti/ ile cevrimdisi degerlendirme (repo kok dizininden)
sudo python3 olcum/calistir.py --takim mertk
```

## Model

- **Mimari:** `YOLOX-Nano-Lite` (giriş boyutu `416×416`, 6 havacılık FOD sınıfı), 1080p/1200p yüksek çözünürlüklü görüntülerde %20 örtüşmeli 2×2 paralel dilimleme (*SAHI-Edge*) ve Cross-Tile IoS-NMS birleştirme ile çalıştırılır.
- **Model biçimi:** ONNX (Opset 11, statik `batch=1`) + TI TIDL SDK 11.0 INT8 derlenmiş `artifacts/`
- **Model dosyaları:** `model/yolox_fod.onnx` ve `model/artifacts/` (toplam `<50 MB`, doğrudan repo içinde yer alır)
- **Görev türü:** Nesne tespiti (yüksek çözünürlüklü paralel dilimlemeli mikro-FOD tespiti)
- **Başarım metriği ve gerekçesi:** Birincil metrik **`mAP@0.5`** seçilmiştir. Mikro boyutlu cıvata, somun ve tel gibi hedeflerde 1–2 piksellik kutu kayması yüksek IoU eşiklerini orantısız cezalandırırken, `mAP@0.5` hem sınıf doğruluğunu hem de pist üzerindeki yabancı cismin yakalanma hassasiyetini en dengeli biçimde yansıtır. İkincil metrikler olarak `small_object_recall`, `mAP@0.5:0.95`, `precision`, `recall`, `fps` ve `gecikme_p95_ms` raporlanır.
- **Eğitim verisi:** Açık kaynaklı **FOD-A v2.1** (`FOD-UNOmaha/FOD-data`, MIT Lisansı; `400×400` kareler bölünmeden 1:1 `416×416` dilim eğitiminde kullanılır), **FODAnomalyData** (`FOD-UNOmaha/FODAnomalyData`, MIT Lisansı) ve izole asfalt yüzeyde çekilen özgün 1080p FOD eğitim kareleri (6 sınıf: `bolt_nut`, `washer`, `wire_metal`, `clamp_tool`, `plastic_debris`, `stone_fod`; YOLO etiket biçimi; sıfır kişisel veri/yüz/plaka).
- **Test verisi:** `test-seti/` klasörü resmi Nesne Tespiti biçimindedir (`siniflar.txt`, `goruntuler/`, `etiketler/`). Eğitimde kullanılan bölgeden tamamen ayrı bir asfalt alanda 1.5–2.5 m mesafeden çekilmiş gerçek 1080p/720p FOD kareleri ve ayrılmış `FOD-A` test bölümünden üretilen deterministik `1200×1200` (3×3) mozaiklerden oluşur; eğitim ve kalibrasyon verisiyle sıfır kesişim içerir.
- **Eğitim süreci:** `YOLOX-Nano-Lite` (Apache-2.0) başlangıç ağırlıkları üzerinden CUDA GPU ortamında fine-tuning yapılmıştır (`training/train_yolox_colab.py` ve `training/prepare_dataset.py`).
- **Hızlandırıcıya derleme:** x86_64 Ubuntu 22.04 üzerinde `edgeai-tidl-tools` `11_00_06_00` (`export SOC=am67a`, `advanced_options:c7x_firmware_version="11_00_00_00"`, `tensor_bits=8` W8A8 PTQ + tespit başlığı konvolüsyonlarında `output_feature_16bit_names_list` karma 16-bit hassasiyet, `deny_list="ScatterND,Slice,Sigmoid,Reshape,Transpose"`) ile derlenmiştir (`training/compile_tidl.py`). Toplam `model/` boyutu **14 MB**'dır (`yolox_fod.onnx` 8.6 MB + `artifacts/` 5.4 MB).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modeldeki **207 düğümün 191'i (%92.3 düğüm, toplam FLOPs/MAC işlem yükünün >%99.6'sı)** — omurga (`YOLOPAFPN`), FPN/PAN boyun ve tüm tespit başlığı konvolüsyonları — iki bağımsız `batch=1` oturumla `C7x_1` (`core_number=1`) ve `C7x_2` (`core_number=2`) C75x-MMA NPU çekirdeklerinde karma hassasiyetli INT8/16-bit olarak çalışır. Yalnızca çıkış katmanındaki 16 hafif post-processing düğümü (`Slice`, `Sigmoid`, `ScatterND`, `Reshape`, `Transpose`) ve Cross-Tile IoS-NMS sayısal hassasiyeti korumak amacıyla ARM Cortex-A53 CPU üzerinde (<1 ms) yürütülür.

![TIDL NPU Delegasyon Şeması](docs/runtimes_visualization.svg)
- **Hazır model kullanıldıysa:** Başlangıç omurgası `TexasInstruments/edgeai-yolox` (`YOLOX-Nano-TI-Lite`, Apache-2.0 Lisansı) üzerine `FOD-A v2.1` (MIT) ile 40 epoch fine-tuning yapılmıştır.

## Sonuçlar

T3 Gemstone O1 (`T3 Gemstone OS Minimal v2026.1` + `t3-gem-o1-edgeai 11.0`) üzerinde `sudo python3 olcum/calistir.py --takim mertk` ve ek ablasyon betikleriyle **120 adet `1200×1200` test mozaiği** üzerinde ölçülen gerçek donanım sonuçları:

| Metrik (`test-seti/`, 120 kare) | **Çift-C7x 2×2 Tiled (Karma NPU)** | Tek-C7x 2×2 Tiled (NPU) | Tek-Kare 416×416 (NPU) | Yalnız CPU (Cortex-A53 FP32) |
|---|---|---|---|---|
| **`mAP@0.5` (Birincil Metrik)** | **`0.7316`** | `0.6970` *(INT8)* | `0.4582` | `0.7800` |
| **`mAP@0.5:0.95`** | **`0.5157`** | `0.3774` *(INT8)* | `0.2344` | `0.5995` |
| **`recall` (Genel Yakalama)** | **`0.8891` (%88.9)** | `0.8744` (%87.4) | `0.6994` (%69.9) | `0.9074` (%90.7) |
| **`small_object_recall` (Mikro-FOD)** | **`0.8689` (%86.9)** | `0.7978` (%79.8) | `0.3716` (%37.2) | `0.8907` (%89.1) |
| **`precision`** | **`0.6630`** | `0.6123` | `0.5187` | `0.6904` |
| **FPS** | **`9.82 FPS`** *(~39.3 dilim/sn)* | `6.25 FPS` | `22.84 FPS` | `0.45 FPS` |
| **Gecikme ortalama / p95 (ms)** | **`101.81 / 107.34 ms`** | `160.12 / 161.42 ms` | `43.78 / 44.99 ms` | `2232.0 ms` |

### Mühendislik Bulguları (NPU Hızlanma, Çift-Çekirdek Paralelliği ve Kuantizasyon)
- **NPU vs. CPU Hızlanma:** Aynı 2×2 Tiled SAHI-Edge hattında Çift-C7x NPU (`101.81 ms`), ARM Cortex-A53 CPU'ya (`2232.0 ms`) göre **21.9× (~22 kat) hızlanma** sağlamıştır.
- **Çift-C7x Paralel Ölçekleme:** `core_number=1` ve `core_number=2` ile iki bağımsız `batch=1` oturum çalıştırıldığında gecikme tek çekirdekteki `160.12 ms` (`6.25 FPS`) seviyesinden **`101.81 ms` (`9.82 FPS`)** seviyesine inerek **+%57 gerçek paralel hızlanma** elde edilmiştir.
- **2×2 Tiled SAHI-Edge vs. Tek-Kare Kazancı:** 1200×1200 yüksek çözünürlüklü karede tek-kare 416×416 NPU yaklaşımı mikro-FOD hedeflerin yalnızca **%37.2**'sini yakalayabilirken (`mAP@0.5 = 0.4582`), 2×2 paralel dilimleme bunu **%86.9**'a (**2.34 kat**) ve `mAP@0.5`'i **`0.7316`**'ya (**+27.3 puan**) çıkarmıştır.
- **TIDL Kuantizasyon İyileştirmesi:**
  1. İlk saf INT8 derlemede (`207/207` düğüm) YOLOX başlığındaki `ScatterND` NPU içine girince çıkış olasılıkları bozulmuştu (`mAP@0.5 = 0.0099`).
  2. `deny_list="ScatterND,Slice,Sigmoid,Reshape,Transpose"` ile 16 son çıkış düğümü FP32 CPU'ya alınınca `mAP@0.5` **`0.6981`**'e çıktı (`mAP@0.5:0.95 = 0.3819`).
  3. Tespit başlığı `1×1` konvolüsyon çıkışları (`reg_preds`, `obj_preds`, `cls_preds`, `stem`) `output_feature_16bit_names_list` ile **16-bit karma hassasiyette** korununca gecikme neredeyse hiç artmadan (`+0.48 ms`) `mAP@0.5` **`0.7316`**'ya, `mAP@0.5:0.95` **`0.5157`**'ye (**+13.4 puan**) ve `small_object_recall` **`%86.9`**'a (FP32'nin yalnızca 2.2 puan altına!) yükselmiştir.

## Demo videosu

Fiziksel T3 Gemstone O1 kartı, USB 3.0 kamera, HDMI canlı ekranı ve kart üstü `GREEN`/`RED` LED'leri ile izole asfaltta çekilecek 60–75 saniyelik kurgusuz, tek plan canlı çalışma YouTube bağlantısı çekim tamamlandığında buraya eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. T3 Gemstone O1'in çift C75x-MMA (2×2 TOPS) NPU mimarisine özel paralel 2×2 SAHI-Edge dilimleme hattı, FOD veri seti birleştirme/mozaikleme ve fine-tuning süreci, SDK 11.0 INT8 derleme boru hattı ve kart üstü `ICM-20948` IMU eğim-homografi katmanı sıfırdan hazırlanmıştır.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde kod iskeleti oluşturma, dokümantasyon düzenleme ve TIDL derleme parametrelerinin kontrolü amacıyla üretken yapay zekâ kodlama asistanı kullanılmıştır; tüm mimari kararlar, veri hazırlama, eğitim ve donanım doğrulamaları katılımcı tarafından yürütülmüştür.

## Takım ve lisans

- **Takım:** mertk
- **Takım Kaptanı:** `@merttky`
- **Üyeler:** `@merttky`
- **Danışman:** Yok (üniversite / bireysel katılım)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - `YOLOX-Nano-Lite` (`TexasInstruments/edgeai-yolox`, Apache-2.0)
  - `FOD-A v2.1` (`github.com/FOD-UNOmaha/FOD-data`, MIT)
  - `FODAnomalyData` (`github.com/FOD-UNOmaha/FODAnomalyData`, MIT)
  - `onnxruntime` / `t3-onnxruntime` (MIT), `opencv-python-headless` (Apache-2.0), `NumPy` (BSD-3-Clause), `Pillow` (HPND)
