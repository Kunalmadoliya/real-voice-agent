# Voice Agent kaise kaam karta hai (Hinglish mein, simple bhasha)

Yeh doc batata hai ki abhi ye project **kaise chal raha hai**: aap bolte ho, computer sunta hai, sochta hai, aur bolke jawab deta hai. Har technical word (tech jargon) ka matlab neeche **example ke saath** diya hai.

---

## 1. Ek line mein poori kahani

> Aap bolte ho → aapke **computer ka GPU** awaaz ko text banata hai → woh text **OpenAI** ko jaata hai → OpenAI jawab likhta hai → OpenAI hi us jawab ko **awaaz** banata hai → speaker se aapko sunai deta hai.

---

## 2. Bada picture (stick diagram)

```
     O                                                        O
    /|\   "Bhai kal ka plan kya hai?"                        /|\  (speaker se awaaz)
    / \                                                      / \
     |                                                        ^
     | mic                                                    |
     v                                                        |
+---------------------------- BROWSER (Chrome / Edge) ---------------------------+
|                                                                                 |
|  [ Mic ] --> [ Kaan: chup kab hua? ] --> [ WAV file ]                           |
|                                              |                                  |
|                                              v                                  |
|                                    POST /inference                              |
|                                              |                                  |
+----------------------------------------------|----------------------------------+
                                               v
                          +----------------------------------------+
                          |  whisper-server.exe  (aapka PC, GPU)    |
                          |  model: ggml-small-q5_1.bin             |
                          |  awaaz  ---->  "bhai kal ka plan kya hai"|
                          +----------------------------------------+
                                               |
                                               v  text
+---------------------------- BROWSER -------------------------------------------+
|                                                                                 |
|  [ Screen pe aapki line ] --> [ Turn khatam? ] --> OpenAI Chat (gpt-4o-mini)    |
|                                                         |  (internet)           |
|                                                         v                       |
|                                     jawab word-by-word aata hai (stream)        |
|                                                         |                       |
|                                     [ Sentence katne wala ]                     |
|                                        |        |        |                      |
|                                        v        v        v                      |
|                                   OpenAI TTS (gpt-4o-mini-tts) har sentence ka  |
|                                        |        |        |                      |
|                                        v        v        v                      |
|                                   [ Speaker: ek ke baad ek bajao ] -------------+--> aapke kaan
+---------------------------------------------------------------------------------+
```

**Kaun kahan chalta hai:**

| Kaam | Kahan chalta hai | Internet chahiye? |
|---|---|---|
| Awaaz → text (Speech to Text) | Aapke PC pe, NVIDIA GPU pe | Nahi |
| Text → jawab (soch) | OpenAI ke server pe | Haan |
| Jawab → awaaz (Text to Speech) | OpenAI ke server pe | Haan |
| Page, mic, speaker, sab control | Aapke browser mein (`public/script.js`) | Nahi |

---

## 3. Agent ke 4 mood (states)

Agent hamesha in 4 mein se ek haalat mein hota hai. Screen pe neeche wala status yahi dikhata hai.

```
                 mic dabaya
     [ OFF ] ----------------> [ LISTENING ]  <-----------------------+
        ^                        |   ^   (sun raha hai)               |
        |   kuch bola nahi,      |   |                                |
        +--- mic dabaya ---------+   |                                |
                                     |                                |
                 aap chup ho gaye    |                                |
                 (turn khatam)       v                                |
                              [ THINKING ]  (OpenAI soch raha hai)    |
                                     |                                |
                 pehla sentence      |                                |
                 bolna shuru         v                                |
                              [ SPEAKING ]  (jawab bol raha hai) -----+
                                                 bolna khatam

   Beech mein mic dabaya (THINKING ya SPEAKING mein)  ==>  turant chup, wapas LISTENING
```

**Example:** Aapne pucha "Canberra kahan hai?". Agent `LISTENING → THINKING → SPEAKING → LISTENING` se guzra. Agar SPEAKING ke beech aapne mic daba diya, toh woh wahin ruk jaata hai aur phir se sunne lagta hai (isko **interrupt** kehte hain).

---

## 4. Step by step: ek baat-cheet ka safar

### Step 1: Mic se awaaz pakadna

```
   O
  /|\  ))))  --> [ mic ] --> har 64 ms ka ek tukda (frame)
  / \
```

- Browser mic se awaaz leta hai, **16,000 samples per second** pe (Whisper ko yahi pasand hai).
- Har **64 millisecond** ka ek chhota tukda banta hai, jise **frame** kehte hain.
- Har frame ki **loudness** (kitna zor se) naapi jaati hai.

### Step 2: "Yeh bolna hai ya sirf shor?"

```
 loudness
   ^
   |        ___        ____
   |   ____|   |______|    |____      <- aapki awaaz (threshold se upar)
   |- - - - - - - - - - - - - - - -   <- threshold (kamre ke shor ka 3 guna)
   |~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~   <- kamre ka shor (fan, AC)
   +---------------------------------> time
```

- Jab aap chup hote ho, code **kamre ka shor** seekh leta hai (fan, AC, traffic).
- Aapki awaaz tab "bolna" maani jaati hai jab woh us shor se **3 guna** zyada ho.
- 0.3 second se chhoti awaaz (click, khaansi) ignore hoti hai.
- Bolna shuru hone se **0.2 second pehle** ki awaaz bhi rakh li jaati hai, taaki pehla akshar ("B" of "Bhai") kat na jaaye.

### Step 3: Awaaz ko tukdon (pieces) mein bhejna

Aap bolte rahoge toh poora khatam hone ka wait nahi hota. Beech beech mein chhote **pieces** bhej diye jaate hain, taaki words screen pe jaldi aayein.

```
 "Bhai kal meeting hai ... (0.45s ruke) ... aur uske baad lunch karenge"
  |____ piece 1 _______|                   |______ piece 2 ____________|
           |                                          |
           v                                          v
      whisper-server                             whisper-server
           |                                          |
           v                                          v
  "Bhai kal meeting hai"                "aur uske baad lunch karenge"
```

Piece kab katta hai:

| Kab | Example |
|---|---|
| 0.45 second chup | "Bhai kal meeting hai" ... ruke |
| 4 second se zyada bole + 0.2 second ki saans | lamba sentence, beech mein saans li |
| 20 second non-stop bole | sabse shaant pal dhoondh ke wahan kaat do |

Pieces **order mein** hi screen pe lagte hain, chahe server kisi ko pehle wapas de de.

### Step 4: Whisper: awaaz se text

```
  [ speech.wav ] --POST /inference--> [ whisper-server.exe ] --> { "text": "bhai kal meeting hai" }
                                       (GPU pe, aapke PC mein)
```

- Browser awaaz ko **WAV file** bana ke `http://localhost:8080/inference` pe bhejta hai.
- `whisper-server.exe` usko **GPU** pe text mein badal deta hai.
- **Hinglish ki trick:** Whisper mein "Hinglish" naam ki koi language nahi hai. Toh hum usse kehte hain "English hai", aur saath mein ek **prompt** dete hain jo Roman Hinglish mein likha hai ("Haan bhai, meri awaaz aa rahi hai?..."). Whisper usi style ki nakal karta hai, toh output `मेरी आवाज़` ki jagah `meri awaaz` aata hai.

Page pe 4 modes hain:

| Mode | Whisper ko kya bola | Output example |
|---|---|---|
| Hinglish | language = en + Hinglish prompt | `kal office jaunga` |
| English | language = en | `I'll go to office tomorrow` |
| Hindi | language = hi | `कल ऑफिस जाऊंगा` |
| Auto | language = auto | jo Whisper ko lage |

> **Dhyan do:** Agar page `localhost:8080` ki jagah kisi aur address se khola (jaise VS Code Live Server `:5500`), toh `/inference` milega hi nahi aur log mein `Server replied 404` aayega. Hamesha `start.bat` chalao aur **http://localhost:8080** kholo.

### Step 5: "Kya aapki baat khatam hui?" (turn detection)

Insaan ki tarah, agent dekhta hai ki aapki **aakhri baat kaise khatam hui**, aur uske hisaab se wait karta hai:

```
 Aakhri words                         Kitna wait karega
 ----------------------------------   -----------------
 "...kal meeting hai."   (full stop)   0.7 second    -> baat poori lagti hai
 "...kal meeting hai"    (kuch nahi)   1.2 second    -> pakka nahi pata
 "...kal meeting aur"    (adhoori)     2.0 second    -> lagta hai aur bologe
```

Adhoore words ki list mein `and, but, so, aur, toh, matlab, lekin, kyunki, umm...` jaise words hain.

**Example:** Aapne bola "Mujhe ek recipe batao jisme paneer **aur**..." aur soche. Agent 2 second rukega, kyunki "aur" ke baad aap kuch aur bologe.

Jaldi bhejna hai? Bolte waqt **mic daba do**, turant chala jaata hai.

### Step 6: OpenAI se jawab (soch)

```
 history (puri baat-cheet)  +  system prompt (rules)
              |
              v
   OpenAI Chat Completions  (gpt-4o-mini, max 200 tokens)
              |
              v
   "Kal" "subah" " 10" " baje" " meeting" " hai." ...   <- word by word (stream)
```

- **History** bheji jaati hai, taaki agent ko pichhli baatein yaad rahein.
- **System prompt** agent ko rules sikhata hai, jaise:
  - jis language mein aap bolo, usi mein jawab do (Hinglish in → Hinglish out)
  - 1 se 3 chhote sentence, seedha jawab pehle
  - koi markdown, emoji, list nahi (kyunki yeh bola jaayega, padha nahi)
  - numbers bolne wale style mein: "500 ₹" nahi, "five hundred rupees"
- Jawab **stream** hota hai: poora jawab banne ka wait nahi, jaise jaise words aate hain, aage bhej dete hain.

### Step 7: Sentence kaatna aur bolna (Text to Speech)

```
 stream:  "Haan, kal meeting das baje hai. Uske pehle email check kar lena."
              |                          |
     sentence 1 poora hua       sentence 2 poora hua
              |                          |
              v                          v
        OpenAI TTS #1              OpenAI TTS #2      <- dono saath saath (parallel) maange
              |                          |
              v                          v
        [ speaker: pehle #1 bajao, phir turant #2 ]   <- order fixed, beech mein gap nahi
```

- Jaise hi ek sentence poora hota hai (`.` `!` `?` `।`), use **turant** awaaz banane bhej dete hain.
- Pehla tukda aur jaldi bhejne ke liye: agar 25+ letters ke baad comma aa gaya, toh wahin se pehla tukda bhej do.
- Awaaz **PCM** format mein aati hai (raw audio, 24 kHz), jo bina decode kiye seedha baj sakti hai, aur aate aate bajna shuru ho jaati hai.
- **Voice** page pe neeche wale menu se chuno (default `marin`). "Hear voice" button se sample sun sakte ho.

### Step 8: Wapas sunna

Bolna khatam → state wapas **LISTENING**. Jab agent bol raha hota hai, tab mic ki awaaz **ignore** hoti hai, taaki woh apni hi awaaz sunke confuse na ho.

---

## 5. Mic button ka kaam (ek hi button, 4 kaam)

```
 Abhi kya ho raha hai?            Mic dabaya toh?
 -------------------------        ------------------------------------
 OFF                        -->   Baat-cheet shuru, sunna chalu
 LISTENING, aap bol rahe ho -->   Jo bola woh abhi bhej do (wait mat karo)
 LISTENING, kuch nahi bola  -->   Baat-cheet band
 THINKING / SPEAKING        -->   Interrupt: chup ho jao, mujhe suno
```

Interrupt pe jitna jawab bol chuka tha, sirf utna hi history mein rehta hai, taaki agent ki yaad sach rahe.

---

## 6. Timing: ek baat mein kya kitna time leta hai (andaza)

```
 aap chup hue
     |-- 0.7 se 2.0s --|  turn khatam ka wait
                       |-- ~0.5s --|  OpenAI ka pehla word
                                   |-- ~0.5s --|  pehle sentence ki pehli awaaz
                                               |>>> agent bolna shuru
```

Asli numbers **"Pipeline log"** (page ke neeche) mein dikhte hain, jaise:

```
59.31s  turn 1: you finished talking
59.31s  state: listening -> thinking
...     tts: first audio of "Haan, kal meeting..." after 0.6s
```

---

## 7. Files kaunsi kya karti hai

```
real voice agent/
|-- start.bat            -> whisper-server chalata hai + page serve karta hai (port 8080)
|-- public/
|   |-- index.html       -> page ka dhaancha: mic button, API key box, mode, voice menu, log
|   |-- style.css        -> page ka look
|   |-- script.js        -> poora dimaag: mic, pieces, Whisper call, OpenAI chat, TTS, states
|-- models/
|   |-- ggml-small-q5_1.bin   -> Whisper ka model (190 MB, git mein nahi)
|-- whisper-gpu/Release/      -> whisper-server.exe, NVIDIA GPU wala (git mein nahi)
|-- whisper/Release/          -> CPU wala version (GPU na ho toh)
```

**Backend nahi hai.** Browser seedha OpenAI ko call karta hai. API key sirf aapke browser ke **localStorage** mein save hoti hai. Isliye yeh page **public internet pe mat daalna**, warna koi bhi aapki key padh sakta hai.

---

## 8. Tech words, simple matlab + example

| Word | Simple matlab | Example |
|---|---|---|
| **STT (Speech to Text)** | Awaaz sunke likh dena | Aap bole "chai peeni hai", screen pe aaya `chai peeni hai` |
| **TTS (Text to Speech)** | Likha hua padh ke bolna | `Namaste!` likha, speaker se "Namaste!" suna |
| **LLM** | Bada AI model jo text padh ke text likhta hai | ChatGPT jaisa dimaag, yahan `gpt-4o-mini` |
| **Whisper / whisper.cpp** | OpenAI ka free STT model, aur usko PC pe chalane wala program | `whisper-server.exe` aapke PC pe chal raha hai |
| **Model file (`.bin`)** | AI ka "seekha hua dimaag" ek file mein | `ggml-small-q5_1.bin` = Whisper ka small, compressed dimaag |
| **q5_1 (quantized)** | Model ko chhota kar diya, thodi si accuracy ke badle | Jaise photo ko compress karna: 1 GB ki jagah 190 MB, quality lagbhag same |
| **GPU** | Graphics card, jo ek saath bahut saare hisaab karta hai | Whisper GPU pe CPU se kai guna tez chalta hai |
| **Server** | Program jo request ka wait karta hai aur jawab deta hai | `whisper-server` audio leta hai, text wapas deta hai |
| **localhost / port** | "Yahi computer" / us computer pe ek darwaza number | `localhost:8080` = aapke PC ka darwaza no. 8080 |
| **Endpoint (`/inference`)** | Server ka ek specific address jahan ek kaam hota hai | `/inference` pe awaaz bhejo, text milta hai |
| **POST request** | Server ko kuch data bhejna | Browser ne WAV file POST ki |
| **404** | "Yeh address mere paas nahi hai" | Galat server (Live Server) se page khola toh `/inference` pe 404 |
| **API** | Do programs ke baat karne ka tareeka | Jaise waiter: aapka order kitchen tak le jaata hai, khana wapas laata hai |
| **API key** | Aapka password jo batata hai ki bill kiske naam | `sk-...` wali key, OpenAI usi se charge karta hai |
| **Stream / streaming** | Poora banne ka wait nahi, jaise jaise bane waise bhejo | YouTube video download hone se pehle hi chalne lagta hai |
| **Token** | Text ka chhota tukda (lagbhag 3/4 word) | "Namaste dost" ≈ 3 tokens. Max 200 tokens = chhota jawab |
| **System prompt** | AI ko pehle se di gayi hidayatein | "Hinglish mein pucha toh Hinglish mein jawab do" |
| **Prompt (Whisper ka)** | Whisper ko style dikhane ke liye example text | Roman Hinglish dikhaya, toh output bhi Roman Hinglish |
| **Few-shot examples** | AI ko 2-4 example dikhao ki achha jawab kaisa dikhta hai | System prompt mein "User: ... Assistant: ..." wale examples |
| **History / context** | Ab tak ki saari baat-cheet jo har baar AI ko bheji jaati hai | Aapne pehle naam bataya tha, agent ko yaad hai |
| **Frame** | Awaaz ka chhota tukda | 1024 samples = 64 ms |
| **Sample rate (16 kHz)** | Ek second mein kitni baar awaaz naapi | 16,000 baar per second |
| **WAV / PCM** | Bina compress ki raw awaaz ka format | Jaise photo ka RAW, MP3 nahi |
| **VAD (Voice Activity Detection)** | Pehchanna ki koi bol raha hai ya sirf shor | Fan ka shor ignore, aapki awaaz pakdi |
| **Noise floor / threshold** | Kamre ka normal shor / awaaz kitni zor ki ho tab "bolna" maane | Shor ka 3 guna = bolna |
| **Pre-roll** | Bolna shuru hone se thoda pehle ki awaaz bhi rakhna | "Bhai" ka "B" kat na jaaye |
| **Turn / turn detection** | Ek insaan ki baari / pehchanna ki baari khatam hui | "...aur" pe ruke, toh agent wait karta hai |
| **Barge-in / interrupt** | Agent bol raha ho tab beech mein usko rokna | Mic dabaya, agent chup |
| **Parallel requests** | Ek saath kai kaam shuru karna | Sentence 1 aur 2 ki awaaz saath saath banwana |
| **Latency** | Bolne aur jawab sunne ke beech ka time | Kam latency = natural baat-cheet |
| **localStorage** | Browser ki chhoti si permanent tijori | API key aur chuni hui voice yahan save hoti hai |
| **Echo cancellation** | Speaker ki awaaz ko mic mein wapas aane se rokna | Browser khud karta hai, upar se agent bolte waqt mic ignore |

---

## 9. Jab kuch gadbad ho (quick check)

| Log mein dikha | Matlab | Kya karo |
|---|---|---|
| `Server replied 404` | Page galat server se khula hai | `start.bat` chalao, **localhost:8080** kholo |
| `Can't reach whisper-server` | whisper-server chal hi nahi raha | `start.bat` chalao, uski window band mat karo |
| OpenAI `401` | API key galat/missing | Page ke upar sahi key daalo |
| OpenAI `429` | Limit ya balance khatam | OpenAI account mein billing check karo |
| Words Hindi script mein aa rahe | Mode "Hindi" ya "Auto" pe hai | Mode "Hinglish" chuno |

---

> **Yaad rakhna:** OpenAI ke saare Speech API (TTS) models **6 January 2027** ko band ho jaayenge. Uske baad awaaz wala hissa OpenAI ke Realtime API pe shift karna padega.
