# Data

## Dataset 1: 5-Shapes (Turtle-generated)

**Classes:** Circle, Hexagon, Pentagon, Square, Triangle  
**Variation:** Multiple colours and sizes  
**Source:** Generated programmatically using Python's `turtle` library

Place in: `data/5-shapes/<class_name>/image_001.png ...`

### Generating the dataset
The images were generated using Python's Turtle library — each shape was drawn with random colour and random size. If you want to regenerate:
```python
import turtle
# See notebook for generation code
```

## Dataset 2: 4-Shapes (Kaggle)

**Classes:** Circle, Star, Triangle, Square  
**Variation:** None — uniform black-and-white images  
**Source:** Kaggle — search "geometric shapes 4 class" or "4 shapes classification"

Place in: `data/4-shapes/<class_name>/image_001.png ...`

**Download link:** https://www.kaggle.com/datasets (search: geometric shapes)

## Expected folder structure

```
data/
├── 5-shapes/
│   ├── circle/
│   ├── hexagon/
│   ├── pentagon/
│   ├── square/
│   └── triangle/
└── 4-shapes/
    ├── circle/
    ├── star/
    ├── triangle/
    └── square/
```

Raw image files are not committed to this repo to keep it lightweight.
