# 3D Face Reconstruction from a Single 2D Image using DECA

## About this project

For this assignment, I tested 3D face reconstruction from a single image using DECA.

I used two photos of the same person:

- `frontal.jpg`
- `profile.jpg`

The frontal and profile images were processed separately. I did not combine the two images into one reconstruction.

My main goal was to see how DECA performs with a frontal image and then test how it behaves when the input is an approximately 90-degree profile image.

---

## Why I chose DECA

I chose DECA because it can reconstruct a 3D face from one image and it also gives useful outputs such as:

- 3D OBJ mesh
- detailed mesh
- depth image
- surface normals
- facial landmarks
- rendered face images

The original DECA repository is:

https://github.com/yfeng95/DECA

DECA also uses the FLAME face model.

---

## Input images

I took two images during the same session.

The frontal image was taken while facing the camera directly with a neutral expression.

The profile image was taken from the side, approximately 90 degrees from the camera.

The original images were in HEIC format, so I converted them to JPG before using them.

I renamed them:

```text
frontal.jpg
profile.jpg
```

For the first reconstruction attempts, I did not manually edit the face or change the facial shape before running DECA.

Later, after the automatic face detector failed on the profile image, I also tried manually cropping the profile photograph so that the complete side of the face was clearly visible.

---

## Environment

I originally tried to set up the project using the normal Colab environment, but DECA is an older project and several dependencies were not compatible with the newest Python and PyTorch versions.

Because of this, I created a separate Python 3.10 environment inside Google Colab.

The main versions I used were:

```text
Python 3.10
PyTorch 2.1.2
torchvision 0.16.2
NumPy 1.26.4
PyTorch3D 0.7.5
```

I also used the FLAME 2020 model and the pretrained DECA model.

---

## Problems I had during setup

The setup was probably the most difficult part of this assignment.

### Chumpy

The normal `chumpy` installation failed, so I installed it from its GitHub repository instead.

### Face Alignment

The original DECA code uses:

```python
face_alignment.LandmarksType._2D
```

but the version I installed uses:

```python
face_alignment.LandmarksType.TWO_D
```

so I changed this in the DECA code.

### Model loading

I also changed:

```python
checkpoint = torch.load(model_path)
```

to:

```python
checkpoint = torch.load(model_path, map_location=self.device)
```

because the pretrained model was saved using another device configuration.

### PyTorch3D

The standard DECA rasterizer gave compatibility problems, especially without a matching CUDA setup.

I therefore used the PyTorch3D rasterizer:

```text
--rasterizer_type pytorch3d
```

PyTorch3D also had to be compiled from source.

I also tried Kaggle with a Tesla T4 GPU, but Kaggle's CUDA compiler was CUDA 13 while my PyTorch environment used CUDA 12.1. Because of this mismatch, PyTorch3D did not compile properly there.

In the end I completed the experiment in Google Colab.

---

## Folder setup

I kept the two input images separate:

```text
myinputs/
├── frontal/
│   └── frontal.jpg
└── profile/
    └── profile.jpg
```

For the additional profile test, I also created a separate folder containing a manually cropped version of the profile photograph.

---

## Frontal reconstruction

I ran DECA on the frontal image first.

The reconstruction was successful and produced several files, including:

```text
frontal_detail.obj
frontal_depth.jpg
frontal_normals.png
frontal_shape_detail_images.jpg
frontal_vis.jpg
```

The detailed mesh is saved as:

```text
frontal_detail.obj
```

The frontal reconstruction looked stable when I rotated the model and viewed it from different angles.

The resulting mesh could be viewed from the front and from a rotated three-quarter/side view.

---

## Profile reconstruction attempt

I then tried the same process separately using the approximately 90-degree profile image.

DECA produced output files such as:

```text
profile_detail.obj
profile_depth.jpg
profile_shape_detail_images.jpg
profile_vis.jpg
```

At first I thought this meant that the profile reconstruction had worked, but after checking the generated input crop more carefully, I found a problem.

DECA's automatic face detector had not selected the complete profile face. Instead, it had mainly detected and cropped the ear and nearby side of the head.

Because the reconstruction was based on the wrong detected region, I do not consider this profile mesh to be a valid reconstruction.

---

## Profile troubleshooting

I checked whether the problem was caused by the orientation of the photograph.

I compared the raw image with an EXIF-corrected version, but both were already upright, so image rotation was not the reason for the failure.

I then manually cropped the original profile image so that the following parts were clearly visible:

- forehead
- eye
- nose
- lips
- chin
- cheek
- ear
- part of the neck

The manually cropped image clearly showed the complete side of the face.

I ran DECA again using this crop in a new input folder so that I would not overwrite the previous results.

However, DECA's internal face detection again selected mainly the ear region instead of the complete profile face.

Because the same problem happened after the manual crop, I treated the profile reconstruction as an unsuccessful attempt caused by failure at the face-detection/preprocessing stage.

---

## Mesh visualization

I wrote a small visualization script called:

```text
Scripts/visualize_mesh.py
```

I used this script to load the `.obj` files and rotate them so I could inspect the generated meshes from different angles.

For the successful frontal reconstruction I generated:

- front view
- three-quarter / rotated view

I also visualized the profile-generated mesh while investigating the problem. These views helped me notice that the profile result was not reliable.

The screenshots are saved in the `Screenshots` folder.

---

## What I observed

The frontal image worked much better with DECA.

The automatic detector correctly found the face and the reconstruction produced a usable 3D mesh.

The profile photograph was very different.

Even though the original image clearly showed the complete side of the face, the detector focused mainly on the ear.

This means the problem happened before the actual 3D reconstruction stage.

The resulting profile mesh therefore cannot be treated as an accurate reconstruction of the original profile photograph.

This experiment showed me that successful creation of an OBJ file does not automatically mean that the reconstruction itself is valid. The preprocessing and detected input also have to be checked.

---

## An important limitation

One limitation I found in this experiment was the difficulty of handling an extreme profile view.

DECA worked well with the frontal image, but the approximately 90-degree profile caused problems in the automatic detection stage.

Another limitation is that DECA still has to predict geometry that cannot be seen in a single photograph.

For example, even with a successful frontal reconstruction, the back and sides of the head are not fully visible in the original image.

The model estimates these areas using the FLAME model and information learned during training.

Because of this, I would describe the result as a plausible reconstruction rather than an exact physical measurement of the person's real face.

I also do not claim any millimetre-level accuracy because I did not have a real 3D scan of the face for comparison.

---

## Possible validation

One simple independent check for the successful frontal reconstruction would be to use the original profile photograph as a second viewpoint.

For example:

1. reconstruct the face only from the frontal image;
2. rotate the frontal 3D model toward a side view;
3. compare its silhouette with the original profile photograph.

The profile photograph was not used to create the frontal model, so it can act as an independent visual reference.

A better validation method would be to compare the DECA mesh with a real 3D face scan, but I did not have one available for this assignment.

---

## Project structure

My final project folder is organised like this:

```text
3D-Face-Reconstruction-DECA/
│
├── 3d_face_reconstruction_from_a_single_2d_image.py
│
├── README.md
│
├── Notebook/
│   └── 3D_Face_Reconstruction_From_A_Single_2D_Image.ipynb
│
├── Results/
│   ├── Frontal/
│   │   ├── frontal_depth.jpg
│   │   ├── frontal_detail.obj
│   │   ├── frontal_shape_detail_images.jpg
│   │   └── frontal_vis.jpg
│   │
│   └── Profile/
│       ├── profile_depth.jpg
│       ├── profile_detail.obj
│       ├── profile_shape_detail_images.jpg
│       └── profile_vis.jpg
│
├── Screenshots/
│   ├── frontal_final_front.png
│   ├── frontal_final_three_quarter.png
│   ├── profile_final_front.png
│   └── profile_final_three_quarter.png
│
└── Scripts/
    └── visualize_mesh.py
```

The files in `Results/Profile/` are retained as evidence of the profile reconstruction attempt. After checking DECA's preprocessing output, I found that these results were generated from an incorrect crop mainly containing the ear, so I do not treat them as a successful profile reconstruction.

I did not include the original personal photographs in the public repository.

---

## Conclusion

The frontal photograph was successfully reconstructed using DECA and produced a complete 3D mesh, depth image and rendered outputs.

The approximately 90-degree profile image was also tested, but the automatic face detector repeatedly selected mainly the ear instead of the complete side of the face.

I checked the image orientation and also manually cropped the photograph so that the full profile face was visible. However, DECA's internal preprocessing still selected the wrong region.

Because of this, I treated the profile result as an unsuccessful reconstruction attempt rather than presenting the generated mesh as a valid result.

The experiment showed that DECA worked well for the frontal photograph in my setup, but an extreme profile view caused a problem at the face-detection stage.

The most difficult parts of the assignment were getting the older DECA dependencies working in the current Colab environment and investigating why the profile result looked incorrect.

---

## References

DECA:

Y. Feng, H. Feng, M. J. Black and T. Bolkart,  
"Learning an Animatable Detailed 3D Face Model from In-The-Wild Images", 2021.

https://github.com/yfeng95/DECA

FLAME:

https://flame.is.tue.mpg.de/

PyTorch3D:

https://github.com/facebookresearch/pytorch3d

---

## AI assistance

I used AI assistance mainly while troubleshooting package installation problems, understanding error messages, fixing compatibility issues in the DECA code, and preparing the mesh visualization script.

I also used AI assistance while investigating the incorrect profile reconstruction and checking different preprocessing attempts.

I ran the experiments myself, checked the reconstruction outputs, inspected the detected input crops, and decided which results were valid based on the actual outputs.
