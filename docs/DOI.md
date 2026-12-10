# DOI deposition (pending acceptance)

The repository is private while the manuscript is under review. To mint a DOI:

1. Create a Zenodo account and link it to the hosting account (or use the Zenodo API token).
2. Deposit the release archive (`git archive --format=tar.gz --prefix=pocket-retrieval/ HEAD`)
   together with the `zenodo.json` metadata in this repository.
3. Zenodo reserves a DOI immediately and activates it on publication. Put the reserved DOI into
   `CITATION.cff` and into the Data availability statement of the manuscript.
4. For a preprint, the same record can be published with `access_right: open` and
   `upload_type: publication` plus the preprint PDF.

Until then, cite the repository URL and the commit hash; `CITATION.cff` carries the version.
