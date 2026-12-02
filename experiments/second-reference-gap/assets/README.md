# Shared reproduction assets

`acquire_gap_assets.py` fetches the pinned upstream source, VDA-S checkpoint, and two Bonn development videos using the [frozen protocol](../common/protocol.json). It checks HTTP ranges and hashes and reuses valid downloaded ranges when retried.

The reproduction release contains a ZIP with two Method B prediction NPZ files. Follow the [Colab instructions](../README.md) to verify the hash and place the archive under the asset directory's `prior/` subdirectory. The repository contains the original B configuration, metrics, and prediction hashes. [Archived B metadata](../fixed/archive_b_metadata/)
