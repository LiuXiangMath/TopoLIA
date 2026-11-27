
The PDBbind datasets used in this work can be downloaded from:

[https://www.pdbbind-plus.org.cn/](https://www.pdbbind-plus.org.cn/)

The pqr data can be found from [here](https://drive.google.com/file/d/1ypUE6o88UrogpuZM_SIe95uhYzhBfMHK/view?usp=drive_link)


The LBA30 and LBA60 datasets can be downloaded from [https://www.atom3d.ai/](https://www.atom3d.ai/)

The dataset for docking power can be downloaded from [here](https://drive.google.com/file/d/1eWJytqq0gzoynxfAhdQunPZwCx9i-DpT/view?usp=drive_link)



After downloading and extracting the datasets, organize the molecular structure files as follows:

```text
data/
├── all-pdbs/
│   └── PDB_ID/
│       ├── PDB_ID_pocket.pdb
│       └── PDB_ID_ligand.mol2
├── all-pqrs/
│   └── PDB_ID.pqr
├── pretrain-pdbs.txt
├── train_data_2007.txt
├── test_data_2007.txt
├── train_data_2013.txt
├── test_data_2013.txt
├── train_data_2016.txt
└── test_data_2016.txt
```

The PDB and MOL2 files provide atomic coordinates for geometric feature construction, while the PQR and MOL2 files provide
additional atomic charge information for electrostatic feature construction.

The input and output paths can be configured in configs/config.py
