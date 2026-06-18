# Hasil dan Pembahasan Training Q-Switch SAC

Analisis ini menggunakan data TensorBoard dari file
`events.out.tfevents.1778977222.trkb-MS-7D99.208881.0`. Data yang dibahas
dibatasi sampai `2.000.000` environment steps. Titik log terakhir yang tersedia
sebelum batas tersebut berada pada step `1.999.444`, sehingga nilai akhir yang
dilaporkan pada pembahasan ini mengacu pada step tersebut.

Plot hasil training tersedia pada folder `plots_revisi/` dengan daftar gambar:

- `01_reward_mean.png`: rata-rata reward episode.
- `02_success_rate.png`: success rate.
- `03_qswitch_selection.png`: frekuensi pemilihan aksi Q-switch.
- `04_critic_loss.png`: critic loss.
- `05_actor_loss.png`: actor loss.
- `06_selected_q.png`: selected Q value.

Secara umum, seluruh grafik menunjukkan bahwa proses training mengalami
peningkatan performa yang jelas sampai batas 2 juta step. Hal ini terlihat dari
kenaikan success rate, peningkatan reward mean ke arah nilai yang lebih baik,
serta perubahan pola pemilihan aksi pada mekanisme Q-switch.

## Ringkasan Hasil Kuantitatif

| Metrik       | Nilai Awal | Nilai Akhir |        Nilai Terbaik / Ekstrem | Keterangan                                        |
| ------------ | ---------: | ----------: | -----------------------------: | ------------------------------------------------- |
| Success rate |     `0,00` |      `0,85` |                         `0,91` | Puncak pada step `1.809.802`                      |
| Reward mean  |  `-353,17` |   `-141,07` |                      `-130,99` | Terbaik pada step `1.812.691`                     |
| Critic loss  |    `0,068` |     `0,193` |               maksimum `38,15` | Spike besar terjadi pada fase awal                |
| Actor loss   |     `2,69` |     `12,10` |               maksimum `16,90` | Digunakan sebagai diagnostik optimisasi           |
| Selected Q   |   `-0,028` |    `-18,25` | rentang `-134,35` s.d. `14,51` | Konsisten dengan reward task yang dominan negatif |

Rata-rata pada 10% awal dan 10% akhir training juga menunjukkan perubahan yang
signifikan. Success rate meningkat dari rata-rata `0,024` pada 10% awal menjadi
`0,802` pada 10% akhir sebelum 2 juta step. Reward mean juga membaik dari
`-386,74` menjadi `-155,21`. Dengan demikian, peningkatan performa tidak hanya
terlihat pada satu titik akhir, tetapi juga tercermin pada tren rata-rata
selama fase akhir training.

## Pembahasan Grafik Reward Mean

Grafik reward mean menunjukkan perubahan rata-rata reward episode selama proses
training. Pada awal training, reward mean berada pada `-353,17` dan sempat
memburuk hingga mencapai nilai minimum `-454,34`. Kondisi ini wajar pada fase
awal reinforcement learning karena policy masih banyak melakukan eksplorasi dan
belum menemukan strategi yang stabil untuk menyelesaikan task.

Setelah sekitar 0,5 juta step, tren reward mulai meningkat secara bertahap.
Peningkatan yang lebih jelas terlihat setelah mendekati 1 juta step, kemudian
reward terus bergerak ke arah nilai yang lebih tinggi sampai akhir analisis.
Pada step `1.999.444`, reward mean mencapai `-141,07`, sedangkan nilai terbaik
yang tercatat sampai 2 juta step adalah `-130,99` pada step `1.812.691`.

Karena reward pada task ini bernilai negatif selama agent belum mencapai kondisi
sukses, reward yang semakin mendekati nol menunjukkan bahwa agent semakin mampu
menghasilkan perilaku yang relevan terhadap penyelesaian task. Dengan kata
lain, grafik reward mean menandakan bahwa policy mengalami peningkatan kualitas
aksi selama training.

## Pembahasan Grafik Success Rate

Grafik success rate merupakan indikator utama keberhasilan task. Pada awal
training, success rate bernilai `0,00`, yang berarti agent belum mampu
menyelesaikan task secara konsisten. Seiring bertambahnya jumlah step, success
rate meningkat secara bertahap dan mencapai `0,85` pada step `1.999.444`.

Beberapa titik penting dari grafik success rate adalah sebagai berikut:

- Success rate melewati `0,50` pada step `1.039.122`.
- Success rate melewati `0,70` pada step `1.371.065`.
- Success rate melewati `0,80` pada step `1.446.548`.
- Success rate melewati `0,90` pada step `1.809.802`.

Nilai maksimum success rate sampai 2 juta step adalah `0,91`. Hal ini
menunjukkan bahwa agent telah mencapai performa tinggi sebelum training
melewati batas 2 juta step. Namun, success rate belum mencapai `0,95`, sehingga
masih terdapat ruang peningkatan apabila training dilanjutkan atau dilakukan
tuning pada hyperparameter dan strategi pemilihan aksi.

Kenaikan success rate yang selaras dengan peningkatan reward mean memperkuat
indikasi bahwa peningkatan reward bukan hanya akibat eksploitasi sinyal reward,
melainkan berkaitan dengan meningkatnya kemampuan agent menyelesaikan task.

## Pembahasan Grafik Q-Switch Selection

Grafik Q-switch selection menunjukkan frekuensi pemilihan sumber aksi oleh
mekanisme Q-switch. Pada grafik ini, sumber aksi yang ditampilkan adalah
`Primitive grasp`, `Primitive insert`, dan `Target policy`. Komponen
`script_lift` tidak ditampilkan karena pembahasan difokuskan pada perbandingan
antara primitive policy dan target policy.

Sampai 2 juta step, proporsi pemilihan aksi adalah:

- Primitive grasp: `46,2%`.
- Primitive insert: `9,3%`.
- Target policy: `29,5%`.

Pada 10% akhir sebelum 2 juta step, proporsinya menjadi:

- Primitive grasp: `44,2%`.
- Primitive insert: `4,1%`.
- Target policy: `23,8%`.

Hasil ini menunjukkan bahwa primitive grasp merupakan sumber aksi yang paling
sering dipilih. Hal tersebut masuk akal karena fase grasping merupakan fase
awal yang sangat menentukan keberhasilan task secara keseluruhan. Jika objek
tidak berhasil didekati atau digenggam dengan baik, maka fase berikutnya tidak
dapat berjalan secara efektif.

Target policy juga memiliki kontribusi yang cukup besar, yaitu `29,5%` dari
seluruh keputusan Q-switch sampai 2 juta step. Ini menunjukkan bahwa target
policy tidak hanya menjadi komponen pasif, tetapi aktif berkompetisi dengan
primitive dalam proses pemilihan aksi. Namun, pemilihan target policy masih
lebih rendah dibanding primitive grasp. Hal ini mengindikasikan bahwa mekanisme
Q-switch cenderung mempertahankan aksi dari primitive yang lebih stabil pada
fase tertentu, sambil tetap memberi kesempatan kepada target policy untuk
mengambil alih ketika critic menilai aksinya lebih baik.

Q-switch tidak sepenuhnya
menggantikan primitive policy, tetapi mengombinasikan primitive policy dan
target policy untuk memperoleh perilaku yang lebih stabil selama training.

## Pembahasan Grafik Critic Loss

Grafik critic loss menggambarkan proses pembelajaran critic dalam memperkirakan
nilai aksi. Pada fase awal training, critic loss menunjukkan spike yang cukup
besar, dengan nilai maksimum `38,15`. Spike ini dapat terjadi karena replay
buffer pada fase awal belum berisi pengalaman yang cukup beragam dan policy
masih berubah cepat akibat eksplorasi.

Setelah fase awal tersebut, critic loss menjadi lebih stabil. Rata-rata critic
loss pada 10% awal adalah `0,419`, sedangkan pada 10% akhir sebelum 2 juta step
turun menjadi `0,293`. Walaupun nilai akhir critic loss (`0,193`) lebih tinggi
dibanding nilai awal pertama yang tercatat (`0,068`), tren rata-rata menunjukkan
bahwa critic menjadi lebih stabil setelah melewati fase spike awal.

Stabilitas critic penting dalam Q-switch karena pemilihan aksi dilakukan
berdasarkan estimasi Q-value dari kandidat aksi. Jika critic tidak stabil,
pemilihan kandidat aksi dapat menjadi tidak konsisten. Oleh karena itu,
penurunan rata-rata critic loss pada fase akhir menjadi indikasi bahwa proses
seleksi Q-switch semakin dapat diandalkan.

## Pembahasan Grafik Actor Loss

Grafik actor loss digunakan sebagai metrik diagnostik untuk melihat proses
optimisasi policy. Actor loss meningkat dari `2,69` pada awal optimisasi menjadi
`12,10` pada step `1.999.444`. Rata-rata actor loss juga meningkat dari `4,13`
pada 10% awal menjadi `12,43` pada 10% akhir.

Pada algoritma SAC, actor loss tidak dapat ditafsirkan sama seperti loss pada
supervised learning. Nilai actor loss yang meningkat tidak secara langsung
berarti performa policy memburuk. Hal ini karena actor loss dipengaruhi oleh
estimasi Q-value, regularisasi entropy, dan dinamika critic. Oleh sebab itu,
actor loss lebih tepat digunakan sebagai indikator dinamika optimisasi, bukan
sebagai ukuran utama keberhasilan task.

Dalam eksperimen ini, walaupun actor loss meningkat, success rate dan reward
mean juga meningkat secara signifikan. Dengan demikian, performa policy tetap
membaik meskipun actor loss menunjukkan peningkatan numerik. Hal ini
menunjukkan pentingnya membaca actor loss bersama metrik performa task, bukan
secara terpisah.

## Pembahasan Grafik Selected Q

Grafik selected Q menunjukkan nilai Q dari aksi yang dipilih oleh mekanisme
Q-switch. Sampai 2 juta step, selected Q memiliki rentang dari `-134,35` sampai
`14,51`. Nilai selected Q pada awal log adalah `-0,028`, sedangkan pada step
`1.999.444` bernilai `-18,25`.

Nilai selected Q yang dominan negatif masih konsisten dengan desain reward pada
task ini. Karena reward bernilai negatif selama task belum sukses dan mendekati
nol ketika berhasil, estimasi return yang dipelajari critic juga dapat berada
pada rentang negatif. Oleh karena itu, selected Q tidak harus bernilai positif
untuk menunjukkan adanya pembelajaran.

Yang lebih penting dari grafik selected Q adalah dinamika perubahannya. Grafik
ini menunjukkan bahwa critic membedakan nilai antar kandidat aksi dan
memberikan dasar bagi Q-switch untuk memilih aksi yang dianggap paling baik
pada state tertentu. Dengan demikian, selected Q berfungsi sebagai indikator
diagnostik terhadap proses seleksi aksi, bukan sebagai metrik keberhasilan
utama.

## Pembahasan Umum

Berdasarkan seluruh grafik, proses training Q-Switch SAC menunjukkan pola
pembelajaran yang positif sampai 2 juta step. Peningkatan paling jelas terlihat
pada success rate dan reward mean. Success rate meningkat sampai `0,85` pada
akhir analisis, sedangkan reward mean meningkat dari `-353,17` menjadi
`-141,07`. Kedua metrik ini saling mendukung dan menunjukkan bahwa agent
semakin mampu menyelesaikan task dengan lebih baik.

Mekanisme Q-switch juga terlihat berperan penting dalam proses training.
Dominasi primitive grasp menunjukkan bahwa primitive masih diperlukan untuk
menjaga stabilitas pada fase awal task. Di sisi lain, kontribusi target policy
yang mencapai `29,5%` menunjukkan bahwa policy hasil pembelajaran tetap
berperan dalam pemilihan aksi. Kombinasi ini menjadi karakteristik utama metode
Q-switch, yaitu memanfaatkan primitive yang sudah tersedia sambil melatih target
policy untuk meningkatkan kemampuan menyelesaikan task.

Critic loss dan selected Q memberikan gambaran tambahan mengenai kestabilan
proses pemilihan aksi. Walaupun terdapat spike pada fase awal, critic loss
menjadi lebih stabil pada fase akhir. Hal ini penting karena critic digunakan
untuk mengevaluasi kandidat aksi dari primitive dan target policy. Dengan critic
yang lebih stabil, keputusan Q-switch menjadi lebih konsisten.

Secara keseluruhan, hasil ini menunjukkan bahwa pendekatan Q-Switch SAC mampu
meningkatkan performa agent dalam task manipulasi sampai batas 2 juta
environment steps. Metode ini tidak hanya meningkatkan success rate, tetapi juga
menunjukkan pola pemilihan aksi yang sesuai dengan konsep hybrid policy, yaitu
menggabungkan keandalan primitive policy dengan fleksibilitas target policy yang
dipelajari selama training.

## Narasi Singkat untuk Bab Hasil

Berdasarkan hasil training sampai 2 juta environment steps, metode Q-Switch SAC
menunjukkan peningkatan performa yang signifikan. Success rate meningkat dari
`0,00` menjadi `0,85`, dengan nilai maksimum `0,91` pada step `1.809.802`.
Peningkatan ini juga diikuti oleh perbaikan reward mean dari `-353,17` menjadi
`-141,07`. Tren tersebut menunjukkan bahwa agent semakin mampu menyelesaikan
task secara konsisten.

Grafik Q-switch selection menunjukkan bahwa primitive grasp menjadi sumber aksi
yang paling dominan dengan proporsi `46,2%`, sedangkan target policy dipilih
sebesar `29,5%`. Hal ini mengindikasikan bahwa metode Q-switch bekerja sebagai
mekanisme hybrid yang mengombinasikan primitive policy dan target policy.
Primitive policy berperan menjaga stabilitas perilaku, sementara target policy
memberikan kontribusi terhadap aksi yang dipelajari selama training.

Selain itu, critic loss menunjukkan penurunan rata-rata dari `0,419` pada 10%
awal menjadi `0,293` pada 10% akhir sebelum 2 juta step. Hal ini menunjukkan
bahwa critic menjadi lebih stabil dalam mengevaluasi kandidat aksi. Dengan
demikian, hasil training mendukung bahwa Q-Switch SAC efektif digunakan untuk
meningkatkan performa agent pada task manipulasi berbasis primitive dan target
policy.
