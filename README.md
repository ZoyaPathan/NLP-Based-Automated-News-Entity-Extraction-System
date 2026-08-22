# NLP-Based Automated News Entity Extraction System

## Overview

The NLP-Based Automated News Entity Extraction System is a Natural Language Processing application designed to automatically identify and extract named entities from news articles.

The system processes unstructured news text and identifies entities such as:

- People
- Organizations
- Locations
- Dates
- Events
- Money
- Products
- Other supported entity types

The project also demonstrates tokenization and Part-of-Speech tagging as part of the NLP preprocessing and linguistic analysis pipeline.

## Objectives

- Process unstructured news articles using NLP.
- Tokenize and analyze textual content.
- Perform Part-of-Speech tagging.
- Identify named entities using Named Entity Recognition.
- Visualize extracted entities.
- Display entity statistics.
- Export extracted entities as CSV.
- Provide an interactive interface for users.

## NLP Pipeline

```text
News Article
     |
     v
Text Processing
     |
     v
Tokenization
     |
     v
POS Tagging
     |
     v
Named Entity Recognition
     |
     v
Entity Analysis
     |
     +----> Entity Visualization
     |
     +----> Entity Statistics
     |
     +----> CSV Export