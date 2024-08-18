# TODO: costruzione del wrapper di AutoencoderKL fornita da MONAI per l'utilizzo delle funzioni di sampling
# 1. creare metodo che accetta un modello addestrato ed un path di immagini .nii preproccessate nella maniera più consona ed effettui l'encoding di tutti i tensori di partenza, salvando questi ultimi in un path 'latent_dataset'
# 2. creare un metodo che decodifichi l'immagine e la trasformi nelle risoluzioni desiderate
# 3. testare il modello codificando e decodificando un'immagine, visualizzandola a schermo
