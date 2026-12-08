# 3D Face Reconstruction from a Single 2D Image using DECA

## About this project

For this assignment, I tested 3D face reconstruction from a single image using DECA.

I used two photos of the same person:

- `frontal.jpg`
- `profile.jpg`

The frontal and profile images were processed separately. I did not combine the two images into one reconstruction.

My main goal was to see how much the quality of the 3D model changes when DECA receives a frontal image compared with a side-profile image.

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

[https://github.com/yfeng95/DECA](https://github.com/yfeng95/DECA)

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

I did not manually edit the face or change the facial shape before running DECA.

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

In the end I completed the reconstruction in Google Colab.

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

The frontal reconstruction looked much more stable when I rotated the model and viewed it from different angles.

The face was also more symmetric compared with the profile reconstruction.

---

## Profile reconstruction

I then ran the same process separately on the profile image.

This also worked successfully.

The main outputs included:

```text
profile_detail.obj
profile_depth.jpg
profile_normals.png
profile_shape_detail_images.jpg
profile_vis.jpg
```

The profile reconstruction worked, but I noticed that it was less accurate when I rotated the reconstructed model toward the front.

I think this happened mainly because the profile image only provides information from one side of the face.

So DECA has to estimate most of the geometry on the hidden side.
---

## Mesh visualization

I also wrote a small visualization script called:

```text
Scripts/visualize_mesh.py
```

I used this script to load the `.obj` files and rotate them so I could inspect the reconstructed face from different angles.

For both reconstructions I generated:

- front view
- three-quarter / rotated view

The screenshots are saved in the `Screenshots` folder.

---

## Frontal vs profile result

The biggest difference I noticed was that the frontal reconstruction was more stable.

With the frontal photograph, DECA can see both sides of the face, including:

- both eyes
- both cheeks
- nose position
- mouth
- overall face width

With the profile photograph, DECA can see the side shape very well, especially the nose, lips, forehead and chin, but it cannot directly see the other half of the face.

Because of this, when I rotated the profile reconstruction, some parts looked more distorted.

This was especially visible around the hidden eye, cheek and opposite side of the nose.

So from my experiment, the frontal image gave the better overall 3D reconstruction.

---

## An important limitation

One thing I learned from this experiment is that a complete-looking 3D model does not mean every part of it was actually measured from the image.

For example, from a profile image, DECA has no direct information about the opposite side of the face.

It predicts that missing geometry using the FLAME model and what the network learned during training.

Because of this, I would describe the result as a plausible reconstruction rather than an exact measurement of the person's real face.

I also do not claim any millimetre-level accuracy because I did not have a real 3D scan of the face for comparison.

---

## Possible validation

One simple way I could check the result is to use the second photograph as a reference.

For example:

1. reconstruct the face only from the frontal image;
2. rotate the 3D model to the side;
3. compare its silhouette with the real profile photograph.

The same idea can be used in reverse for the profile reconstruction.

A better validation method would be to compare the DECA model with a real 3D face scan, but I did not have one available for this assignment.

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

I did not include the original personal photographs in the public repository.

---

## Conclusion

Both the frontal and profile images were successfully reconstructed using DECA.

The frontal image gave the better overall result because more facial information was visible in the original image.

The profile image still produced a complete 3D model, but the parts of the face that were not visible in the original photo were mainly predictions made by the model.

The most difficult part of the assignment was not the actual reconstruction, but getting the older DECA dependencies to work with the current Colab environment.

After fixing the dependency and compatibility problems, both reconstructions were completed successfully.

---

## References

DECA:

Y. Feng, H. Feng, M. J. Black and T. Bolkart,
"Learning an Animatable Detailed 3D Face Model from In-The-Wild Images", 2021.

[https://github.com/yfeng95/DECA](https://github.com/yfeng95/DECA)

FLAME:

[https://flame.is.tue.mpg.de/](https://flame.is.tue.mpg.de/)

PyTorch3D:

[https://github.com/facebookresearch/pytorch3d](https://github.com/facebookresearch/pytorch3d)

---

## AI assistance

I used AI assistance mainly while troubleshooting package installation problems, understanding error messages, fixing compatibility issues in the DECA code, and preparing the mesh visualization script.

I ran the experiments myself, checked the reconstruction outputs, and compared the frontal and profile results.
