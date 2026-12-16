# AdaCheck için eğitim sırasında kopya haritasını yenileme

Bu proje, AdaCheck’in §4–6’da tarif edilen başlangıç profillemesini küçük bir PyTorch deneyinde yeniden kurar. Dört CPU işçisi Gloo üzerinden haberleşir. Her işçi bir ortak parametre, bir grup parametresi ve bunların Adam durumlarıyla eğitim yapar. Varsayılan değişim senaryosunda grup durumları 7. adımda farklı işçilere taşınır. Böylece önceki ve sonraki kopya haritaları açıkça görülebilir.

[AdaCheck, FAST ’26, §4–6 ve §8](https://www.usenix.org/system/files/fast26-liu-weijie.pdf)

## Çalıştırma

VS Code’da `adacheck-dynamic-redundancy-map` klasörünü aç. Python eklentisinden `.venv` ortamını seç, ardından **Tasks: Run Task** menüsünden deney veya dashboard görevini başlat.

Gerekenler Python 3.10+ ve Gloo desteği olan bir CPU PyTorch kurulumudur.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Proje klasöründe aşağıdaki komut macOS’ta dört işçiyi başlatır. Varsayılan deney 16 adımlık sabit ve değişen düzenleri beş politikayla çalıştırır. Linux’ta arayüz adı genellikle `lo` olur.

```bash
GLOO_SOCKET_IFNAME=lo0 python3 -m torch.distributed.run \
  --master-addr=127.0.0.1 --master-port=29633 --nproc-per-node=4 demo.py
```

İşçi yerleşim değişikliği bilgisinin checkpoint katmanına iletilmediği senaryo da çalıştırılabilir.

```bash
GLOO_SOCKET_IFNAME=lo0 python3 -m torch.distributed.run \
  --master-addr=127.0.0.1 --master-port=29633 --nproc-per-node=4 demo.py \
  --scenario unannounced --mode adaptive
```

## Kopya haritası politikaları

| Politika | Profilleme | Checkpoint yazımı |
| --- | --- | --- |
| `static` | İlk iki normal eğitim adımı | Karşılaştırma için başlangıç haritasını doğrudan kullanır. Yazılan kayıt diskten okunup doğrulanır. |
| `periodic` | İlk iki adım ve her yazımın ardından mümkün olan ilk iki normal eğitim adımı | Bu adımdaki eşitliği kontrol eder. Eski grupları gerekirse böler ve ayrışan durumları kaydeder. |
| `static_verified` | İlk iki normal eğitim adımı. | Yazımda aday kopyaları doğrular. Haritayı tekrar öğrenmez. |
| `full` | Profilleme yapmaz. | Sekiz mantıksal paketin tümünü yazar. |
| `adaptive` | İlk iki adım. Bildirilen yerleşim değişiminde pencere sıfırlanır. Bildirimsiz ayrışmada checkpoint'ten sonraki iki adım örneklenir. | Checkpoint anında aday kopyaları doğrular ve ayrışan durumları kaydeder. |

Bir aday grubun üyeleri, iki ayrı adımın her birinde birbirleriyle aynı BLAKE2s özetini vermelidir. Her özet parametreyi ve Adam tensörlerini birlikte kapsar. Checkpoint için o adımdaki özetler tekrar karşılaştırılır. İki önceki gözlem gelecekteki eşitliği garanti edemediği için bu kontrol, yazılacak anlık görüntüde eski harita yüzünden veri atılmasını önler. Kopya haritası, ilgili checkpoint’in kendi manifestinde yer alır. Okuma işlemi, sonradan üretilen haritalara ihtiyaç duymaz.

## Sonuçları okuma

Her çalıştırma `runs/trial-*/` altında yeni bir klasör oluşturur. `results.json`, profillenen adım numaralarını ve checkpoint başına yazılan durum paketi sayısını, gerçek dosya boyutunu, yazım süresini ve geri yüklemede uyuşmayan rank’leri içerir. Doğrulama, her checkpoint’i diskten okuyup o adımdaki parametre ve Adam tensörleriyle bayt düzeyinde karşılaştırır. `write_ms` yazma ve eşzamanlama süresini, `profile_ms_rank0` profillemede ölçülen özeti çıkarma, iletişim ve gruplama süresini verir.

Sabit senaryoda dört işçide sekiz mantıksal paket vardır. Bunlar üç benzersiz paket olarak kaydedilebilir. Değişim senaryosunda ortak paket yine tek kopyadır. Grup kopyaları 7. adımda önceki rank eşlerini değiştirir. Sekizinci adımın checkpoint’i, eski haritanın doğru bir geri yükleme sağlayıp sağlamadığını gösterir.

## AdaCheck’e entegrasyon

Prototip makaledeki çevrimdışı kopya tespiti ve kayıt planını ele alır. Küçük deneyde hash paylaşımı için `all_gather_object`, veri için aynı makinede yerel disk kullanılır. Makaledeki halka algoritması, uzak CPU güncellemesi ve gradyan temelli artımlı checkpoint zinciri bu prototip kapsamının dışındadır. Normal deney yaşayan işçilerle diskten geri okumayı sınar. Ayrı kurtarma deneyi gerçek bir yerel işçi çıkışından sonra eğitimi yeniden başlatır. Ayrı arıza seçenekleri, eksik ve bozuk dosyaya karşı daha eski kayda dönüşü sınar. Çok düğümlü performans ve fiziksel depolama kaybı ayrı deneyler gerektirir.

Asıl sisteme eklerken checkpoint manifestinde harita neslini tut. Harita değişip daha önce atlanan bir durum artık kaydedilecekse o durumun tam parametre ve optimizer paketini uzak belleğe temel durum olarak yaz. Yeni gradyanları bu temel yazım tamamlandıktan sonra yeni nesle bağla. Böylece önceki nesle ait checkpoint ve gradyan zinciri kendi planıyla kurtarılabilir.

## Deney paneli

VS Code’da **Tasks: Run Task** komutundan **AdaCheck dashboard’unu aç** görevini seç. Terminalden başlatmak için PyTorch kurulu Python ile `python3 dashboard.py --open` çalıştır. Panel varsayılan olarak `http://127.0.0.1:8765` adresinde açılır.

Senaryoyu, politikayı, toplam adım sayısını, checkpoint aralığını ve yerleşim değişimi adımını seç. **Deneyi çalıştır** yeni bir dört işçili PyTorch işlemi başlatır. Ayarlar yeni deneye uygulanır. Dashboard çalışırken checkpoint boyutu, paket sayısı, yazma süresi ve geri yükleme sonucu güncellenir. Grafikten veya tablodan bir adım seçerek kayıt manifestindeki işçi eşleşmelerini görebilirsin. **Deney geçmişi** terminalden ve panelden tamamlanan çalıştırmaları açar. Canlı terminal alanı panelin başlattığı son çalıştırmayı gösterir.

Canlı demoyu başlatmadan önce sol formda **Bildirimsiz değişim**, **Beş politikayı karşılaştır**, toplam **64** adım, kayıt aralığı **4** ve değişim adımı **7** seç. Geçmişten bir kayıt seçmek formun değerlerini değiştirmez. **Deney durdu** görünürse hata ayrıntıları için **Canlı terminal çıktısı** bölümünü aç.

Harita hücresindeki **Kendi kaydı**, ilgili işçinin o paketi yazdığını gösterir. **İşçi 0** gibi bir değer paketin o işçinin dosyasından okunduğunu belirtir. **Grup ayrıldı** bir kopya adayı artık eşleşmediği için kontrolün onu bağımsız bir paket olarak kaydettiğini gösterir.


## Kontrollü işçi arızası deneyi

Bu deney 8. adımda doğrulanmış bir checkpoint yazar, 10. adımda işçi 2'yi durdurur ve dört işçiyi yeni bir süreç grubunda tekrar başlatır. Her işçi manifestte kendisine ait paketleri okuyup hem parametreyi hem Adam durumunu kurar. 12. adımda sonuçlar aynı iş yükünün kesintisiz çalıştırmasıyla bayt düzeyinde karşılaştırılır.

```bash
python3 recovery_demo.py --output "runs/recovery-$(date +%Y%m%d-%H%M%S)"
```

İlk grup kontrollü arıza sırasında `exitcode: 42` ve `ChildFailedError` yazar. Betik arıza kaydını doğruladıktan sonra yeni grubu açar. Son `recovery.json` raporunda `mismatched_ranks: []` kesintisiz eğitimle eşleşmeyi gösterir. Dashboard açıldığında en son kurtarma raporunu gösterir. Varsayılan `after` senaryosu tamamlanmış kayıttan sonra süreç çıkışını sınar. `--fault during` seçildiğinde 10. adımda rank 0 kendi shard dosyasına arşivin yarısını yazıp diske aktardıktan sonra durur. Bekleyen klasörde yarım dosya kalır ve bu checkpoint yayımlanmaz. `--fault corrupt` yayımlanmış bir dosyayı değiştirir, `--fault missing` dosyayı kaldırır. Bütün işçiler okunabilen son checkpoint üzerinde anlaşır. Yeni manifest işçi gruplarını, yerleşim durumunu ve dosyaların SHA-256 özetlerini içerir. Eski manifestlerle normal okuma desteklenir. Ölçümde yazım süresi dosya özetini hesaplamayı, diskten okuma süresi dosya özetini doğrulamayı da içerir.

## Sonuçları karşılaştırma

- Önce **Geri yükleme** sütununa bak. Uyuşmayan işçiler varsa küçük bir dosya yanlış durum saklamış olabilir.
- **Paket**, yazılan parametre ve Adam durumu grubu sayısıdır. **Disk**, bu paketlerin ve manifestin toplam dosya boyutudur. Sabit yerleşimde üç, kopya elemesiz tam kayıtta sekiz paket beklenir.
- **Harita v1/v2/v3**, aktif aday haritanın sürümüdür. **Grup ayrıldı** deniyorsa manifestin o checkpoint için kullandığı eşleşmeler, aday haritadaki grubun güvenli biçimde bölünmüş halidir.
- **Yazım** disk yazımı ve işçilerin beklemesini, **Harita kontrolü** adayları doğrulama süresini, **Diskten okuma** işçi 0’ın checkpoint okuma süresini gösterir. Profillemeyle aynı adımdaki hash ve iletişim süresi profillemeye yazılır. Yazım ve okuma ölçümleri uçtan uca eğitim süresi değildir.
- Kısa demo olarak bildirimsiz değişim, toplam 12 adım, kayıt aralığı 3 ve yerleşim değişimi 9 seç. 9. adımda güvenlik kontrolünün beş pakete çıktığını, 12. adımda üç pakete döndüğünü gör.


## Doğrulama ile yenilemenin etkisini ayırma

Bildirimsiz değişim için 64 adım, kayıt aralığı 4 ve değişim adımı 7 seç. **Beş politikayı karşılaştır** seçeneğiyle her politika 16 checkpoint alır. Aşağıdaki değerler depoda arşivlenen tek koşuya aittir.

| Politika | Hatalı kayıt | Toplam paket | Hash taraması |
| --- | ---: | ---: | ---: |
| Sabit | 15 | 48 | 2 |
| Sabit + doğrulama | 0 | 78 | 18 |
| Periyodik + doğrulama | 0 | 50 | 48 |
| Tetiklemeli + doğrulama | 0 | 50 | 20 |
| Tam kayıt | 0 | 128 | 0 |

Hash taraması, tensör özetlerinin çıkarılıp paylaşılmasıdır. Profilleme ve doğrulama aynı adıma denk gelirse bir tarama sayılır. Süre raporu her işçinin tüm koşudaki birikimli tensör hash, hash paylaşımı, doğrulama ve yazım sürelerini ayrı saklar. Her koşunun `results.json` dosyasındaki `timing_by_rank_ms` dizisi, dört işçinin birikimli sürelerini verir. İşçiler eşzamanlı çalıştığı için işçi ortalaması toplam geçen eğitim süresi yerine kullanılamaz.

Aşağıdaki süreler tek koşuda dört işçinin birikimli sürelerinin ortalamasıdır. Disk boyutu, politikanın 16 checkpoint boyunca yazdığı toplamdır.

| Politika | Hash + paylaşım (ms) | Yazılan boyut (KiB) | Yazım (ms) |
| --- | ---: | ---: | ---: |
| Periyodik | 93,3 | 691 | 64,2 |
| Tetiklemeli | 39,0 | 691 | 67,6 |
| Sabit + doğrulama | 33,5 | 1.088 | 69,0 |

Tetiklemeli politika periyodiğe göre daha az hash işi yaptı. Sabit + doğrulamaya göre yaklaşık %36 daha az disk kullandı. Tetiklemeli ve Sabit + doğrulama yazım süreleri birbirine yakın ve tek koşuya ait.

Ham süreler ve checkpoint ölçümleri [results.json](results/results.json) dosyasında, panelin görünümü [dashboard.png](results/dashboard.png) dosyasında.

Dört arıza koşusu da 8. adımdaki checkpoint’e döndü ve 12. adımda uyuşmayan işçi kalmadı. [Kayıttan sonra](results/recovery-after.json) · [Yazım sırasında](results/recovery-during.json) · [Bozuk dosya](results/recovery-corrupt.json) · [Eksik dosya](results/recovery-missing.json)

Dashboard’da **Yerleşim değişim adımları** kutusuna `6, 14` gibi bir liste girilebilir. Terminalde aynı iş için `--change-at 6 --change-at 14` yazılır. Küçük testleri PyTorch kurulu ortamda `python3 -m unittest -v test_adacheck` ile çalıştır.

Prototip iki adet 1024 elemanlı parametreyi, deterministik eğitim girdilerini ve bir yerel diski kullanır. RNG durumu ve veri imleci checkpoint’e dahil değildir. Ayrı arıza alanlarına yayılmış yedekler, gerçek ZeRO/EP düzenleri ve AdaCheck’in uzak optimizer’ı bu ölçümlerin kapsamı dışındadır.

## Tekrarlı ölçüm ve yarım yazım testi

`demo.py --tensor-elements N` iki yapay parametrenin her birine `N` eleman verir. Varsayılan 1024'tür. Adam momentleri parametreyle birlikte büyür. Aşağıdaki karşılaştırma 64 adım, 4 adımda bir checkpoint ve 7. adımda bildirimsiz yerleşim değişimi kullanır.

```bash
python3 benchmark.py --tensor-elements 1024 65536 262144 --repeats 3 --output runs/scaling-benchmark.json
```

Her tekrar dört Gloo işçisiyle yeni bir süreç grubu başlatır. Politika sırası tekrarlar arasında döner. Geçici checkpoint dosyaları her tekrardan sonra temizlenir. Rapor her tekrarın ham sonuçlarını, sürelerin medyanını ve gözlenen aralığı içerir. Hash, paylaşım ve yazım süreleri işçi başına birikimli sürelerin ortalamasıdır. `trial_wall_ms` dört işçinin en uzun koşu süresidir ve diskten geri okuma ile bayt karşılaştırmasını da içerir. [Ölçekleme sonuçları](results/scaling-benchmark.json)

Üç tekrarın medyanları aşağıdadır. Yazım süresi shard checksum hesabını ve işçiler arası senkronizasyonu içerir.

| Tensör başına eleman | Tetiklemeli hash + paylaşım (ms) | Yazım, tetiklemeli / tam (ms) | Disk, tetiklemeli / tam (MiB) |
| ---: | ---: | ---: | ---: |
| 1.024 | 34,2 | 56,4 / 59,9 | 0,67 / 1,69 |
| 65.536 | 189,3 | 450,6 / 752,3 | 37,59 / 96,19 |
| 262.144 | 659,3 | 1.272,2 / 3.214,8 | 150,09 / 384,19 |

Tetiklemeli ve periyodik politikalar her boyutta 50 durum paketi üretti. Tetiklemeli politika 20, periyodik politika 48 hash taraması yaptı. Sabit + doğrulama 78, tam kayıt 128 paket üretti. En büyük boyda tetiklemeli politika tam kayda göre yaklaşık %61 daha az alan kullandı. Hash, paylaşım, doğrulama ve yazım toplamının medyanı küçük boyda tam kayıtta daha düşüktü. Orta ve büyük boyda bu toplam tetiklemeli politikada daha düşüktü. Ölçümler CPU üzerinde iki yapay tensörle alındı.

Uçtan uca test, dört işçinin diske yazdığı ağırlıkları ve Adam durumlarını geri okur ve canlı durumlarla bayt düzeyinde karşılaştırır. Ayrı test, shard yazan rank 0'ın yarım arşiv bıraktığını ve kurtarmanın önceki sağlam kaydı kullandığını kontrol eder.

```bash
python3 -m unittest -v test_adacheck test_adacheck_e2e
python3 recovery_demo.py --fault during --output "runs/recovery-writer-$(date +%Y%m%d-%H%M%S)"
```

Arıza deneyinde yarım shard'ın boyutu ve okunamadığı kurtarma başlamadan doğrulanır. [Yazım sırasında arıza raporu](results/recovery-during.json)
