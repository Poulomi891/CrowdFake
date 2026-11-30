# CrowdFake Dataset

**CrowdFake: Advancing Face Manipulation Detection from Portraits to Group Photographs**

## 1. Dataset Overview

CrowdFake is a benchmark dataset designed to evaluate face manipulation detection in multi-person group photographs. Unlike conventional deepfake datasets that predominantly focus on individual facial images, CrowdFake introduces localized facial manipulations within group photographs while preserving the surrounding scene and other faces.

The base (non-corrupted) dataset comprises **12,000 group photographs**, including 3,000 real and 9,000 manipulated images generated using three distinct face manipulation strategies.

## 2. Dataset Structure

    CrowdFake/
    ├── Real_groupphotos/
    ├── replicated_groupphotos/
    ├── morphed_groupphotos/
    ├── synthetic_groupphotos/
    └── README.md

  --------------------------------------------------------------------------------------------------------
  Folder                     Category                               Abbreviation          Number of images
  -------------------------- -------------------------------------- ---------------- ---------------------
  `Real_groupphotos`         Real group photographs                 REAL                             3,000

  `replicated_groupphotos`   Intra-image Face Replication           FR                               3,000

  `morphed_groupphotos`      Intra-image Face Morphing              FM                               3,000

  `synthetic_groupphotos`    Inter-image Cross-identity Synthesis   CR                               3,000

  **Total**                                                                                     **12,000**
  --------------------------------------------------------------------------------------------------------

## 3. Real Group Photographs

The `Real_groupphotos` folder contains 3,000 authentic group photographs sourced from the **Images of Groups** dataset. Each group photograph is accompanied by a corresponding JSON annotation file containing:

-   The index assigned to each face present in the group photograph.
-   The facial bounding box coordinates associated with each indexed face.

Face indices are zero-based. These annotations provide spatial information about individual faces and identify the source and target face regions used during manipulation.

## 4. Manipulated Group Photographs

The manipulated subset contains 9,000 group photographs, with 3,000 images for each of the following manipulation strategies. Each manipulated photograph contains one manipulated face.

### 4.1. Intra-image Face Replication (FR)

**Folder:** `replicated_groupphotos`

The face at index `0` is replicated onto the face at index `1` within the same group photograph. The source face is aligned and blended into the target facial region.

-   Source face: index `0` of the original group photograph.
-   Target face: index `1` of the same group photograph.
-   Manipulated face index: `1`.
-   Number of images: 3,000.

### 4.2. Intra-image Face Morphing (FM)

**Folder:** `morphed_groupphotos`

The faces at indices `0` and `1` within the same group photograph are morphed by combining their facial landmarks and appearance. The resulting morphed face replaces the original face at index `1`.

-   Source faces: indices `0` and `1` of the original group photograph.
-   Target face: index `1` of the same group photograph.
-   Manipulated face index: `1`.
-   Number of images: 3,000.

### 4.3. Inter-image Cross-identity Synthesis (CR)

**Folder:** `synthetic_groupphotos`

The face at index `0` from a source image in the external **Human Faces** dataset is aligned and blended into the facial region at index `0` of the real group photograph, replacing the original identity.

-   Source face: index `0` of an external Human Faces image.
-   Target face: index `0` of the original group photograph.
-   Manipulated face index: `0`.
-   Number of images: 3,000.

## 5. Manipulation Index Summary

The following table identifies the manipulated facial region using the face indices in the original group photograph's JSON annotation.

  ----------------------------------------------------------------------------------------
  Manipulation      Source face index   Target face index   Source dataset
  ----------------- ------------------- ------------------- ------------------------------
  REAL              Not applicable      None                Images of Groups

  FR                `0`                 `1`                 Same group photograph

  FM                `0` and `1`         `1`                 Same group photograph

  CR                `0`                 `0`                 Human Faces (external image)
  ----------------------------------------------------------------------------------------

## 6. Source Datasets

-   **Images of Groups:** Gallagher, A. C., and Chen, T. (2009). *Understanding Images of Groups of People*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 256--263.
-   **Human Faces:** Gupta, A. (2020). [Human Faces Dataset](https://www.kaggle.com/datasets/ashwingupta3012/human-faces).

## 7. Citation

If you use CrowdFake in your research, please cite the accompanying manuscript:

Borade, S., Bhattacharya, P., and Agarwal, A. *CrowdFake: Advancing Face Manipulation Detection from Portraits to Group Photographs*.
