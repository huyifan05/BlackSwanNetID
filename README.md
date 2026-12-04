# BlackSwanNetID
**Undergraduate research project -- Università della Svizzera Italiana. 2026**  
Intrinsic Dimension analysis of Black Swan events in financial markets under a graph theoretic approach.

## Statement of purpose
*The following repository serves as an archive of exploratory computational research. It documents the implementations, experiments and methodological investigations conducted throughout the project.*  
### **It is not currently intended as a fully reproducible or standalone software package.**

## Research context
This project investigates the application of Intrinsic Dimension (ID) estimation and Bayesian inference to financial networks.  
The project has been conducted under the supervision of Prof. Antonietta Mira and Tommaso Bozzi during the fall semester of 2026 at Università della Svizzera Italiana (USI), as a first undergraduate academic project.

The main objective is to explore whether multiscale intrinsic dimension signatures can characterize the geometry of financial networks and serve as a meaningful holistic summary statistic for inferring the generative parameters of the network.

## Data
The empirical analysis uses the dataset **Black Swan events in the financial market: A network approach (Świetlik, Agata; Siudak, Dariusz (2024))**, comprising two minimum spanning trees constructed from correlation structures among S&P500 stocks.  
It analyses the network structure of S&P500 stocks before and during the "crisis", which refers to the period including the COVID-19 pandemic and the Russo-Ukrainian war.  
Link to dataset: **https://data.mendeley.com/datasets/z8phkgphm9/1**

## References
- Intrinsic Dimension (ID): estimation of discrete intrinsic dimension at multiple scales using DADApy
  **https://github.com/sissa-data-science/DADApy**  
  Macocco, I., Glielmo, A., Grilli, J. & Laio, A. Intrinsic dimension estimation for discrete metrics. Phys. Rev. Lett. 130, 067401. **https://doi.org/10.1103/PhysRevLett.130.067401** (2023).
- Approximate Bayesian Computation (ABC) and Sequential Monte Carlo (SMC): Macocco, I., Mira, A. & Laio, A. Intrinsic dimension as a multi-scale summary statistics in network modeling. Sci Rep 14, 17756 (2024). **https://doi.org/10.1038/s41598-024-68113-3**
- The simulations rely entirely on the code from abc-net: **https://github.com/imacocco/ABC-NET**
  *Note: I've manually cloned this repository into external/abcnet. Some files have been cloned and modified to fit the project's needs, namely custom_pyabc_custom.py and smc_abc_custom.py*
