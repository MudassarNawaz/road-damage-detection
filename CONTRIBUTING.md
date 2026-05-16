# Contributing to Road Damage Detection

Thank you for your interest in contributing to this project! We welcome contributions from the community to make this project better.

## How to Contribute

### Reporting Bugs

Before creating bug reports, check the issue list to avoid duplicates. When creating a bug report, include:

- **Descriptive title**
- **Clear description** of the issue
- **Steps to reproduce** the problem
- **Expected behavior** vs **actual behavior**
- **Screenshots or error messages** (if applicable)
- **Your environment**: OS, Python version, PyTorch version

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When suggesting an enhancement:

- Use a clear, descriptive title
- Provide a detailed description with examples
- Explain the use case and benefits
- List any additional features or components needed

### Pull Requests

1. **Fork the repository** and create your branch from `main`
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Set up development environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Make your changes**
   - Keep commits atomic and well-documented
   - Follow PEP 8 style guidelines
   - Add comments for complex logic
   - Ensure reproducibility (use seed_utils for random operations)

4. **Test thoroughly**
   - Run the affected modules: `python run_simple.py`
   - Test edge cases
   - Ensure no regressions

5. **Commit and push**
   ```bash
   git add .
   git commit -m "type: descriptive message"
   git push origin feature/your-feature-name
   ```

6. **Create a Pull Request**
   - Use a descriptive title
   - Reference any related issues (#123)
   - Describe what changes were made and why
   - Include testing details

## Code Style Guidelines

### Python Style
- Follow **PEP 8** conventions
- Use meaningful variable and function names
- Maximum line length: **88 characters** (use Black formatter)
- Add docstrings to all functions and classes

### Example function:
```python
def calculate_damage_metrics(predictions, ground_truth):
    """
    Calculate performance metrics for damage detection.
    
    Args:
        predictions (np.ndarray): Model predictions
        ground_truth (np.ndarray): Ground truth labels
    
    Returns:
        dict: Dictionary containing precision, recall, F1 score
    """
    # Implementation
    pass
```

### File Organization
- **src/**: Core module implementations
- **tests/**: Unit tests (if adding)
- **results/**: Generated outputs (git-ignored)
- **dataset/**: Data files

## Development Workflow

1. **For Module Changes**: Make changes in `src/module*.py` files
2. **For New Utilities**: Add to appropriate utility files (`utils.py`, `model_utils.py`)
3. **For Visualization**: Modify `src/visualization.py`
4. **For Configuration**: Update `src/config.py`

## Running Tests

```bash
# Run the main pipeline
python run_simple.py

# Run GUI application
python gui_application.py

# Run specific module
python -c "from src.module1_image_processing import run_module1; run_module1()"
```

## Documentation

- Update **README.md** if adding new features or changing usage
- Update **COMMANDS.md** if adding new command examples
- Add docstrings to new functions using the format shown above

## Commit Message Guidelines

Use conventional commit format:
```
type(scope): subject

body (optional)
footer (optional)
```

**Types**: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

**Example**:
```
feat(module3): add ResNet18 transfer learning support

- Implemented ResNet18 backbone with fine-tuning
- Added learning rate scheduling
- Tested on RDD2022 dataset
```

## Questions?

- Check existing issues and documentation
- Open a discussion thread for general questions
- Reference relevant papers or resources

## Code of Conduct

### Our Pledge
We are committed to providing a welcoming and inclusive environment for all contributors.

### Expected Behavior
- Use welcoming and inclusive language
- Be respectful of differing opinions
- Accept constructive criticism gracefully
- Focus on what is best for the community

### Unacceptable Behavior
- Harassment, discrimination, or offensive comments
- Trolling or deliberate disruption
- Publishing others' private information

---

Thank you for contributing to make road damage detection better! 🚀
