# Markdown Basics

Markdown is a lightweight markup language for writing formatted text using a
plain-text editor. It is the primary input format for documents ingested into
Taiji.

## Common elements

### Headings

Use `#` for headings. The number of `#` characters determines the heading level:

```markdown
# Heading 1
## Heading 2
### Heading 3
```

Taiji extracts heading paths from markdown files and uses them for heading-boost
scoring during retrieval.

### Emphasis

```markdown
*italic* or _italic_
**bold** or __bold__
***bold italic***
```

### Lists

```markdown
- Item one
- Item two
  - Nested item

1. First step
2. Second step
```

### Links and code

```markdown
[Link text](https://example.com)

`inline code`

```python
# code block
print("hello")
```
```
