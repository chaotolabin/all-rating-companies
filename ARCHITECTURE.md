# Project Architecture

## Overview
This project consists of two main components that were previously separate and have now been merged into a single repository:

1. **Backend_Merge-merge_fin**: Python Flask API backend service
2. **Clustering-company-main-1**: React TypeScript frontend application

## Directory Structure

```
all-rating-companies/
├── .git/                               # Git repository
├── .gitignore                         # Git ignore rules
├── README.md                          # Main project documentation
├── LICENSE                            # MIT license
├── Backend_Merge-merge_fin/           # Python Backend Service
│   ├── src/                          # Source code
│   │   ├── api/                      # REST API layer
│   │   ├── core/                     # Business logic
│   │   ├── infra/                    # Infrastructure
│   │   ├── utils/                    # Utilities
│   │   ├── config.py                 # Configuration
│   │   └── main.py                   # Entry point
│   ├── data/                         # Data files (gitignored)
│   ├── cache/                        # Cache files (gitignored)
│   ├── docs/                         # Documentation
│   ├── requirements.txt              # Python dependencies
│   ├── pyproject.toml               # Python project config
│   └── README.md                     # Backend documentation
└── Clustering-company-main-1/        # Frontend Workspace
    ├── package.json                  # Workspace package.json
    └── Clustering-company-main/      # React Application
        ├── client/                   # React client app
        ├── server/                   # Express server
        ├── shared/                   # Shared TypeScript schemas
        ├── package.json              # App dependencies
        ├── vite.config.ts            # Vite configuration
        └── tsconfig.json             # TypeScript config
```

## Technology Stack

### Backend (Python)
- **Framework**: Flask 2.0+
- **ML Libraries**: scikit-learn, pandas, numpy
- **Architecture**: Clean Architecture with SOLID principles
- **API**: RESTful with CORS support
- **Features**: Clustering, Tiering, Classification

### Frontend (React)
- **Framework**: React 18 + TypeScript + Vite
- **UI**: shadcn/ui + Radix UI + Tailwind CSS
- **State**: Zustand for global state management
- **Visualization**: Plotly.js for interactive charts
- **Build**: Vite with hot module replacement

## Development Workflow

### Initial Setup
1. Clone repository
2. Setup backend virtual environment
3. Install backend dependencies
4. Setup frontend dependencies
5. Start both services

### Running the Application
- Backend runs on `http://localhost:5000`
- Frontend runs on `http://localhost:3000`
- Frontend proxies API calls to backend

## Integration Points

### Data Flow
1. Frontend uploads CSV files
2. Backend processes clustering/tiering
3. Results returned via API
4. Frontend visualizes in interactive charts

### API Communication
- RESTful endpoints with JSON payloads
- CORS enabled for cross-origin requests
- Error handling and validation on both ends
- Real-time progress tracking

## Deployment Considerations

### Backend Deployment
- Use gunicorn for production WSGI server
- Environment variables for configuration
- Data directory structure requirements
- Python 3.8+ compatibility

### Frontend Deployment
- Static build output from Vite
- Environment variables for API endpoints
- CDN-friendly asset optimization
- Modern browser support (ES2020+)

## Project History
- Originally two separate repositories
- Backend focused on ML algorithms and data processing
- Frontend focused on user interface and visualization
- Merged for unified development and deployment workflow