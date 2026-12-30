# Montana

Bilgisayarınızda çalışan, Türkçe konuşan kişisel asistan ve okul koçu. API anahtarı istemez; sohbet için kendi bilgisayarınızdaki Ollama modelini kullanır.

![Montana ana ekranı](ekran/ana_ekran.png)

## Neler yapar

**Sınavlara birlikte hazırlanır.** "Yarın matematik sınavım var" dediğinizde takvime yazar, konuları ve vaktinizi sorar, saatli bir plan kurar. Sınavdan sonra nasıl geçtiğini sorar ve zorlandığınız konuyu programınıza tekrar olarak ekler.

**Ders çalıştırır.** 11. sınıf müfredatındaki konuları Vikipedi'den araştırıp anlatır, soru sorar, yazılı kâğıdı hazırlar ve yanlışlarınızı tekrar ettirir.

**Program kurar.** Deneme sonuçlarınıza, soru kayıtlarınıza ve müfredattaki yerinize bakarak haftalık çalışma programı çıkarır.

![Çalışma programı](ekran/calisma_programi.png)

**Günlük işleri takip eder.** Takvim, ödev, yapılacaklar, notlar, sınav ortalaması, ders çizelgesi ve devamsızlık.

**Görür ve duyar.** Sesle konuşabilir, kameradaki ya da ekrandaki şeyi sorabilirsiniz.

## Kurulum

Python 3.13 ile denendi.

1. [Ollama](https://ollama.com)'yı kurun ve modeli indirin (birkaç GB yer kaplar):

   ```bash
   ollama pull gemma3
   ```

2. Yalnızca macOS'ta, mikrofon için:

   ```bash
   brew install portaudio
   ```

3. Bu klasörde gerekli paketleri kurun:

   ```bash
   pip3 install -r requirements.txt
   ```

4. Çalıştırın:

   ```bash
   python3 main.py
   ```

Ollama olmadan da takvim, not ve ders takibi çalışır; serbest sohbet ve konu anlatımı için model gerekir.

## Sizi tanıması için

`ornek_profil.json` dosyasını kopyalayın, adını `hafıza.json` yapın ve kendi bilgilerinizi yazın. Montana açılışta okur, dosya değişince kendini günceller. **`hafıza.json` kişiseldir, kimseyle paylaşmayın ve GitHub'a yüklemeyin.**

## Örnek cümleler

| Söyleyin | Montana |
|---|---|
| "Cuma günü kimya yazılım var" | Takvime yazar, planlamaya başlar |
| "Eve geldim" | Varsa sınavınızı, yoksa gününüzü sorar |
| "Matematikten 85 aldım" | Notu kaydeder, ortalamanızı tutar |
| "Serbest düşmeyi anlamadım" | Baştan ve daha basit anlatır |
| "Bana fizikten yazılı hazırla" | Yazılı kâğıdı hazırlar |
| "Bugün matematikten 40 soru çözdüm 4 yanlış" | Kaydeder, netinizi hesaplar |
| "Geri al" | Son kaydı siler |

## Kısayollar

| Tuş | İş |
|---|---|
| F2 / F3 | Bir kez dinle / sürekli dinle |
| F4 / Esc | Sesi aç-kapat / sustur |
| F5 | Haftalık rapor |
| F7 / F8 | Kamera / ekrana bak |
| F9 / F10 | Ders çalıştır / çalışma masası |
| F11 | Tam ekran |

## Gizlilik

Kayıtlarınız, sohbetleriniz ve görüntüleriniz bilgisayarınızda kalır; veritabanı `~/.montana_asistan` klasöründedir. İnternete yalnızca şunlar gider:

- **Mikrofon:** ses kaydı, yazıya çevrilmek üzere Google'a
- **Montana'nın sesi:** okunacak metin Microsoft'a (F4 ile kapatabilirsiniz)
- **Konu araştırması:** aranan konu adı Vikipedi'ye

## Bilinen sınırlar

- Yalnızca macOS'ta (Apple Silicon) denendi. Windows ve Linux'ta denenmedi; canlı kamera tanıma gibi bazı özellikler macOS'a özeldir.
- Hatırlatmalar yalnızca Montana açıkken çalışır.
- Müfredat yalnızca 11. sınıf içindir (2026-2027).
- Küçük bir yerel model kullanıldığı için cevaplar yanlış olabilir. Önemli bilgileri ders kitabınızdan doğrulayın.

## Kaynaklar

`müfredat.json`, Millî Eğitim Bakanlığı'nın [taslak çerçeve planlarından](https://tymm.meb.gov.tr/taslak-cerceve-planlari/ortaogretim) ve [Din Öğretimi çerçeve yıllık planlarından](https://dogm.meb.gov.tr/www/cerceve-yillik-planlar/icerik/2257) derlenmiştir. Bu proje resmî değildir, Bakanlıkla bir bağlantısı yoktur.

Kod, yapay zekâ (Claude) yardımıyla geliştirildi.

## Lisans

[GPL-3.0](LICENSE)
