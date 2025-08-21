# User Manual

Complete guide to using the Facial Recognition System for processing, searching, and managing face catalogs.

## Overview

The Facial Recognition System allows you to:
- Process large collections of images to detect and catalog faces
- Search for similar faces across your image collections
- Manage multiple catalogs (e.g., one per disc image or event)
- Generate thumbnails and visual comparisons
- Resume interrupted processing sessions

## Basic Workflow

1. **Create a catalog** from a directory or disc image
2. **Process images** to detect faces and generate embeddings
3. **Search for similar faces** using query images
4. **Manage and organize** your catalogs

## Command Reference

### Processing Images

**Process a directory:**
```bash
./face_recognition process --disc-path "/path/to/images" --catalog-name "vacation_2019"
```

**Process with custom settings:**
```bash
./face_recognition process \
  --disc-path "/Volumes/PhotoDisc" \
  --catalog-name "family_photos" \
  --batch-size 100 \
  --force
```

**Options:**
- `--disc-path`: Path to directory or mounted disc image
- `--catalog-name`: Unique name for this catalog
- `--batch-size`: Number of images to process in each batch (default: 50)
- `--force`: Recreate catalog if it already exists

### Searching for Similar Faces

**Basic search:**
```bash
./face_recognition search \
  --query-image "/path/to/face.jpg" \
  --catalog-name "vacation_2019"
```

**Advanced search:**
```bash
./face_recognition search \
  --query-image "/path/to/query.jpg" \
  --top-k 50 \
  --threshold 0.8 \
  --show-thumbnails
```

**Search all catalogs:**
```bash
./face_recognition search \
  --query-image "/path/to/face.jpg" \
  --top-k 20
```

**Options:**
- `--query-image`: Image containing the face to search for
- `--catalog-name`: Specific catalog to search (omit to search all)
- `--top-k`: Number of results to return (default: 20)
- `--threshold`: Minimum similarity score (0.0-1.0, default: 0.7)
- `--show-thumbnails`: Display thumbnail paths in results

### Managing Catalogs

**List all catalogs:**
```bash
./face_recognition list-catalogs
```

**View catalog statistics:**
```bash
./face_recognition stats --catalog-name "vacation_2019"
```

**Resume interrupted processing:**
```bash
./face_recognition resume --catalog-name "vacation_2019"
```

**Clean up and optimize:**
```bash
./face_recognition cleanup --catalog-name "vacation_2019"
```

**Export catalog data:**
```bash
./face_recognition export \
  --catalog-name "vacation_2019" \
  --output-path "/path/to/backup.json"
```

### System Information

**View configuration:**
```bash
./face_recognition config
```

**Show version information:**
```bash
./face_recognition version
```

**Get help:**
```bash
./face_recognition --help
./face_recognition process --help
```

## Working with Disc Images

### Mounting Disc Images

Before processing, mount your disc image:

```bash
# Mount a DMG file
hdiutil mount /path/to/photos.dmg

# The mounted volume will appear in /Volumes/
ls /Volumes/

# Process the mounted disc
./face_recognition process \
  --disc-path "/Volumes/PhotoDisc" \
  --catalog-name "disc_photos"

# Unmount when done
hdiutil unmount /Volumes/PhotoDisc
```

### Best Practices for Disc Images

1. **Use descriptive catalog names:**
   - `family_vacation_2019`
   - `wedding_photos_smith`
   - `archive_disc_01`

2. **Process one disc at a time:**
   - Prevents memory issues
   - Allows for better organization
   - Enables recovery if interrupted

3. **Keep disc images accessible:**
   - Store on fast external drives
   - Ensure reliable connections
   - Have backup copies

## Understanding Results

### Similarity Scores

- **0.90-1.00**: Very likely the same person
- **0.80-0.89**: Probably the same person
- **0.70-0.79**: Possibly the same person or similar features
- **0.60-0.69**: Some similarity but likely different people
- **Below 0.60**: Different people

### Confidence Scores

Face detection confidence indicates how certain the system is that it found a face:
- **0.90-1.00**: Very confident face detection
- **0.80-0.89**: Good face detection
- **0.70-0.79**: Acceptable face detection
- **Below 0.70**: Uncertain detection (may include false positives)

### Quality Scores

Quality scores consider factors like:
- Face size in the image
- Image sharpness and clarity
- Lighting conditions
- Face angle and pose
- Position in the image

## File Organization

### Catalog Structure

Each catalog creates the following structure:

```
catalogs/
└── vacation_2019/
    ├── faces.db              # SQLite database with face metadata
    ├── embeddings.faiss      # Vector database for similarity search
    ├── embeddings.faiss.metadata  # Metadata for vector database
    └── thumbnails/
        ├── faces/            # Individual face thumbnails
        │   ├── 1_0.webp
        │   ├── 1_1.webp
        │   └── ...
        └── context/          # Context thumbnails showing face location
            ├── 1_0.webp
            ├── 1_1.webp
            └── ...
```

### Thumbnail Files

- **Face thumbnails**: 128x128 pixel crops of detected faces
- **Context thumbnails**: 256x256 pixel images showing face location in original image
- **Format**: WebP for optimal compression on M1
- **Naming**: `{image_id}_{face_index}.webp`

## Performance Tips

### Processing Large Collections

1. **Use appropriate batch sizes:**
   - Small images (< 2MP): batch size 100-200
   - Large images (> 5MP): batch size 25-50
   - Very large images (> 20MP): batch size 10-25

2. **Monitor system resources:**
   ```bash
   # Check memory usage
   vm_stat
   
   # Monitor CPU temperature (if you have monitoring tools)
   sudo powermetrics -i 1000 -n 1 --samplers cpu_power,smc
   ```

3. **Optimize for your system:**
   - Close unnecessary applications
   - Use fast SSD storage
   - Ensure good cooling

### Search Performance

1. **Use appropriate thresholds:**
   - Higher thresholds (0.8+) for precise matches
   - Lower thresholds (0.6+) for broader searches

2. **Limit result counts:**
   - Use `--top-k 20` for interactive searches
   - Use `--top-k 100+` for comprehensive analysis

### Storage Management

1. **Catalog sizes:**
   - ~10-50KB per face (embeddings + metadata)
   - ~5-15KB per thumbnail
   - Total: ~15-65KB per detected face

2. **Cleanup regularly:**
   ```bash
   ./face_recognition cleanup --catalog-name "catalog_name"
   ```

## Troubleshooting

### Processing Issues

**"No faces detected" message:**
- Check image quality (not too blurry, dark, or small)
- Verify face detection confidence threshold
- Try different image formats

**"Out of memory" errors:**
- Reduce batch size: `--batch-size 25`
- Close other applications
- Check available system memory

**Processing is very slow:**
- Verify M1 optimization is working
- Check CPU usage in Activity Monitor
- Ensure images are on fast storage (SSD)

### Search Issues

**No similar faces found:**
- Lower the similarity threshold: `--threshold 0.6`
- Ensure query image contains a clear face
- Check if catalog has been processed successfully

**Unexpected results:**
- Review similarity scores
- Check face detection quality in original images
- Consider that similar-looking people may appear as matches

### Database Issues

**Catalog won't load:**
```bash
# Try resuming incomplete processing
./face_recognition resume --catalog-name "problem_catalog"

# Or clean up the catalog
./face_recognition cleanup --catalog-name "problem_catalog"
```

**Corrupted database:**
- Check logs in `logs/face_recognition.log`
- Consider recreating the catalog with `--force`
- Restore from export if available

## Advanced Usage

### Batch Processing Multiple Discs

```bash
#!/bin/bash
# Script to process multiple disc images

DISC_DIR="/path/to/disc/images"
MOUNT_POINT="/Volumes/TempMount"

for dmg_file in "$DISC_DIR"/*.dmg; do
    echo "Processing $dmg_file"
    
    # Mount the disc
    hdiutil mount "$dmg_file" -mountpoint "$MOUNT_POINT"
    
    # Extract catalog name from filename
    catalog_name=$(basename "$dmg_file" .dmg)
    
    # Process the disc
    ./face_recognition process \
        --disc-path "$MOUNT_POINT" \
        --catalog-name "$catalog_name" \
        --batch-size 75
    
    # Unmount the disc
    hdiutil unmount "$MOUNT_POINT"
    
    echo "Completed $catalog_name"
done
```

### Automated Similarity Searches

```bash
#!/bin/bash
# Search for a person across all catalogs

QUERY_IMAGE="/path/to/person.jpg"
OUTPUT_FILE="search_results_$(date +%Y%m%d_%H%M).json"

./face_recognition search \
    --query-image "$QUERY_IMAGE" \
    --top-k 100 \
    --threshold 0.75 \
    --show-thumbnails > "$OUTPUT_FILE"

echo "Results saved to $OUTPUT_FILE"
```

## Getting Help

For additional support:

1. **Check the logs:** `logs/face_recognition.log`
2. **Run with verbose output:** `./face_recognition --verbose <command>`
3. **Review the FAQ:** `docs/faq.md`
4. **Check troubleshooting guide:** `docs/troubleshooting.md`

## Next Steps

- Learn about the [API documentation](api.md) for programmatic usage
- Read the [development guide](development.md) to contribute or customize
- Check out [advanced examples](examples/) for complex workflows