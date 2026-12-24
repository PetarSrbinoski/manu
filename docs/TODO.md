# Research backlog

This backlog records future research and prerequisites. It is not an execution plan. Follow the approval and evaluation rules in [AGENTS.md](../AGENTS.md) before starting an item.

- [ ] **Explore MedGemma and the Meta model referred to as “SEM 3” for better PET/CT segmentation.** The Meta model is SAM 3 (`facebook/sam3`), per the supervisors' notebook. SAM 3 and MedSAM2 work has started as the [promptable foundation model study](../experiments/promptable-fm-lymphoma/README.md); MedGemma is still open there (arm E). Compare out-of-the-box use and, if appropriate, fine-tuning against the [current MANU U-Net baseline](../experiments/manu-unet/README.md). When work starts, give distinct methods their own [implementation folders](../methods/README.md#add-a-method) and record the comparison as a study. This backlog entry does not start experiment design, model downloads or training.
- [ ] **Get access to the college GPU cluster.** Access is now available (SLURM + Singularity, see `hpc/`). Still confirm permission to keep the data there. The intended use is model training and fine-tuning once access and permission to use the data there are confirmed.
