# medical-3D-DDPM

**Author**: AndreaBasile97

**Email**: andreabasile97@gmail.com

**Version**: Enter the project version

The goal of this project is to implement a 3D-DDPM useful to generate 3D medical images like MRIs and dealing with small sample problem.

## Repository structure
```
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
├── docs               <- Directory for documentation.
├── example            <- Directory for test scripts and src.
├── models             <- Trained and serialized models, model predictions, or model summaries.
├── notebooks          <- Directory with Jupyter notebooks.
├── references         <- Directory containing project references.
├── reports            <- Generated HTML, PDF, LaTeX, etc. reports.
│   └── figures        <- Graphs and figures generated to use in reports.
├── src                <- Project source code.
│   ├── data           <- Scripts to download or generate data.
│   ├── features       <- Scripts to turn raw data into features.
│   ├── models         <- Scripts to train and use models.        
│   └── visualization  <- Scripts to create visualizations.
├── test               <- Project test code.
│   ├── data           
│   ├── features       
│   ├── models             
│   └── visualization  
├── Makefile           <- Makefile with `make install_requirements` command.
├── README.md          <- Project markdown file created.
├── requirements.txt   <- Txt file containing all requirements to install in venv.
├── setup.sh           <- Allows you to configure git and DVC.
```