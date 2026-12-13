# VAE su CelebA con kernel CUDA in Numba

Progetto per il corso di GPU Computing dell'Università degli Studi di Milano.

Un Variational Autoencoder convoluzionale viene addestrato su CelebA a 64×64. Due sue operazioni sono riscritte come kernel CUDA in [Numba](https://github.com/NVIDIA/numba-cuda) e inserite in PyTorch con `torch.autograd.Function`, con forward e backward scritti a mano:

- il **reparameterization trick**, z = μ + e^(ℓ/2)·ε con ℓ = log σ². Il rumore ε è generato dentro il kernel con Philox4x32-10 e Box–Muller; nel backward viene rigenerato invece di essere salvato;
- la **loss**, cioè l'ELBO negativa (BCE con logits + KL). È una riduzione parallela in un solo lancio, con risultato deterministico: ciclo grid-stride, warp shuffle e ultimo blocco che somma i parziali. È confrontata con altre due riduzioni: un atomic per termine, e shared memory con un atomic per blocco.

La versione Numba è confrontata con quella PyTorch standard per tempo GPU, tempo per chiamata, numero di kernel, banda e memoria, prima sulle singole operazioni e poi sul training completo.

## Contenuto

| File | Descrizione |
|---|---|
| [`vae_numba.ipynb`](vae_numba.ipynb) | notebook con tutto il codice e gli output dell'esecuzione |
| [`relazione.pdf`](relazione.pdf) | relazione |
| [`presentazione.pdf`](presentazione.pdf) | slide della presentazione |
| [`report/`](report/) | sorgente LaTeX della relazione; il notebook salva le figure in `report/figures/` |
| [`requirements.txt`](requirements.txt) | dipendenze Python |

## Risultati principali

Misure su una NVIDIA GeForce RTX 5060 Ti (36 SM, 16 GB, banda teorica 448 GB/s).

Forward e backward delle due operazioni a batch 1024:

| | PyTorch | Numba |
|---|---|---|
| reparameterization trick: kernel lanciati | 8 | 2 |
| loss: kernel lanciati | 28 | 3 |
| loss: tempo GPU | 2,51 ms | 0,64 ms |
| loss: banda utile | 101 GB/s | 401 GB/s |
| loss: memoria di picco | 96 MB | 49 MB |

- La loss Numba è fino a 4 volte più veloce sulla GPU e usa metà della memoria.
- Il reparameterization trick lancia 2 kernel invece di 8, ma sui tensori piccoli del VAE resta più lento per chiamata: conta il costo di lancio da Python, 53 µs contro i 38 µs del forward PyTorch completo.
- Fra le riduzioni, R2 è veloce quanto quella in shared memory sui batch grandi e 2,5 volte più veloce a batch 128. Usa un solo kernel, è deterministica e ha un errore rispetto al float64 sotto 10⁻⁷. PyTorch è fino a 7 volte più lento.
- Nel training lo step completo guadagna dall'1,3% (batch 128) al 3,6% (batch 1024), in linea con la legge di Amdahl: le due operazioni sono solo l'1,4–4,6% dello step PyTorch. A batch 64 Numba perde l'1,6% per il costo di lancio.
- Dopo 20 epoche la loss di test è la stessa: 6400,6 per immagine con Numba, 6400,4 con PyTorch.

![Immagini di test, ricostruzioni e volti generati dal modello addestrato con i kernel Numba](report/figures/samples.png)

## Come eseguire

Serve una GPU NVIDIA. Il notebook è stato eseguito con Python 3.14, PyTorch 2.14.1 (CUDA 13.0) e numba-cuda 0.30.4.

```bash
pip install -r requirements.txt
```

**Dataset.** Scaricare le immagini allineate di CelebA (`img_align_celeba.zip`, 202.599 foto 178×218) dalla [pagina ufficiale](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) e mettere lo zip, o la cartella estratta, in `data/`. Alla prima esecuzione il notebook crea `data/celeba64_uint8.npy` (circa 2,5 GB), con crop centrale 148×148 e resize a 64×64; le esecuzioni successive leggono direttamente quel file. Lo split è quello ufficiale.

Poi basta eseguire il notebook dall'inizio alla fine, con Jupyter o VS Code: sulla RTX 5060 Ti ci vogliono circa 7 minuti. Le figure vengono salvate in `report/figures/`.

**Relazione.** Si compila dalla cartella `report/` con `pdflatex main.tex`, lanciato due volte. Numeri e tabelle sono in `report/generated/`.

## Autore

Massimiliano Capparuccia
