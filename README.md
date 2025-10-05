# Company Rating & Clustering Analytics Platform

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.0+-blue.svg)](https://flask.palletsprojects.com/)
[![React](https://img.shields.io/badge/React-18+-blue.svg)](https://reactjs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.0+-blue.svg)](https://www.typescriptlang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Hệ thống phân tích và đánh giá doanh nghiệp toàn diện, kết hợp **clustering (phân cụm)** và **tiering (xếp hạng)** cho phân tích tài chính doanh nghiệp. Dự án gồm backend API service (Python Flask) và frontend web application (React TypeScript).

## 🎯 Tổng quan

### Chức năng chính
- **🔍 Clustering Pipeline**: Phân cụm doanh nghiệp dựa trên embedding matrices và chỉ số tài chính
- **📊 Tiering System**: Xếp hạng chỉ số thành 8 mức (T1-T8) 
- **🤖 KNN Classification**: Phân loại doanh nghiệp mới dựa trên models đã học
- **📈 Interactive Visualization**: Scatter plots 2D với PCA projection
- **💼 Company Rating**: Dashboard đánh giá và phân tích rủi ro

### Kiến trúc hệ thống
```
all-rating-companies/
├── Backend_Merge-merge_fin/     # Python Flask API Backend
│   ├── src/                     # Source code
│   ├── data/                    # Data files
│   ├── docs/                    # API documentation
│   └── requirements.txt         # Python dependencies
├── Clustering-company-main-1/   # React TypeScript Frontend
│   └── Clustering-company-main/
│       ├── client/              # React application
│       ├── server/              # Express server
│       └── shared/              # Shared schemas
└── README.md                    # This file
```

## 🚀 Quick Start

### Prerequisites
- **Python 3.8+** với pip
- **Node.js 18+** với npm/yarn
- **Git**

### Backend Setup (Flask API)

```bash
# Navigate to backend directory
cd Backend_Merge-merge_fin

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run backend server
python -m src.main
```

Backend sẽ chạy tại: `http://localhost:5000`

### Frontend Setup (React App)

```bash
# Navigate to frontend directory
cd Clustering-company-main-1/Clustering-company-main

# Install dependencies
npm install

# Start development server
npm run dev
```

Frontend sẽ chạy tại: `http://localhost:3000`

## 📚 Documentation

### Backend API
- **[API Documentation](Backend_Merge-merge_fin/docs/API.md)** - Chi tiết các endpoints
- **[File Structure](Backend_Merge-merge_fin/docs/WHATFILESDO.md)** - Vai trò từng file/thư mục
- **[Architecture Overview](Backend_Merge-merge_fin/OVERALL.md)** - Tổng quan kiến trúc

### Frontend Application
- **Modern React 18** với TypeScript và Vite
- **UI Components**: shadcn/ui + Radix UI + Tailwind CSS
- **State Management**: Zustand store
- **Data Visualization**: Plotly.js for interactive charts
- **File Processing**: Papa Parse for CSV handling

## 🔧 Core Features

### Backend Features
- **RESTful API** với 8+ endpoints chính
- **Clean Architecture** tuân thủ SOLID principles
- **Multiple Algorithms**: KMeans, DBSCAN, Mean Shift
- **Auto K-Selection** dựa trên silhouette score
- **Comprehensive Metrics**: Silhouette, Calinski-Harabasz, Davies-Bouldin
- **Data Export**: CSV, JSON formats
- **Error Handling & Validation**
- **CORS Support** cho frontend integration

### Frontend Features
- **Interactive Control Panel** cho clustering parameters
- **Real-time Progress Tracking** với logs
- **2D Scatter Plot Visualization** với zoom, pan, selection
- **Multiple Analysis Tabs**:
  - Cluster Visualization
  - Optimal K-Value Analysis  
  - Company Rating Dashboard
  - Real Data Testing
- **File Upload** với drag-and-drop support
- **Export Functionality** (CSV/JSON/PNG)
- **Responsive Design** desktop/mobile

## 🛠️ API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/meta` | GET | Health check service |
| `/cluster/run` | POST | Chạy clustering pipeline |
| `/classify/companies` | POST | KNN classification cho companies mới |
| `/tiers/all` | POST | Tính tiers toàn dữ liệu |
| `/tiers/cluster` | POST | Tiers cho cluster cụ thể |
| `/indicator` | GET | Danh sách chỉ số available |
| `/score` | POST | Convert values → tier labels |

## 💾 Data Requirements

### Input Data Format
- **CSV files** với financial indicators
- **Sector-based organization** (A.csv, B.csv, etc.)
- **Required columns**: taxcode, sector, cluster_label, financial metrics
- **Embedding files**: company_matching.jsonl, embedding.txt, names.json

### Example Data Structure
```csv
taxcode,sector,STD_RTD71,STD_RTD1,empl_qtty,cluster_label
0100100008,G,0.374,1.429,6132,2
0100200015,A,0.256,1.123,854,1
```

## 🧪 Testing

### Backend Tests
```bash
cd Backend_Merge-merge_fin
pytest src/tests/ --cov=src --cov-report=html
```

### Frontend Tests
```bash
cd Clustering-company-main-1/Clustering-company-main
npm run test
```

## 🤝 Contributing

1. Fork repository
2. Create feature branch: `git checkout -b feature/new-feature`
3. Commit changes: `git commit -m 'Add new feature'`
4. Push to branch: `git push origin feature/new-feature`
5. Create Pull Request

### Development Guidelines
- **Code Style**: Black (Python), Prettier (TypeScript)
- **Linting**: Flake8 (Python), ESLint (TypeScript)
- **Type Checking**: MyPy (Python), TypeScript compiler
- **Testing**: pytest (Python), Jest/Vitest (JavaScript)

## 📄 License

Copyright © 2024 Company Rating Team

Distributed under the MIT License. See `LICENSE` for more information.

## 🏢 Business Value

### Use Cases
- **Credit Scoring & Risk Assessment**
- **Market Segmentation** by financial health
- **Investment Analysis** và portfolio management
- **Benchmarking** companies against industry peers
- **Regulatory Compliance** reporting

### Key Benefits
- **Automated Classification** of new companies
- **Visual Analytics** for pattern recognition  
- **Scalable Architecture** for enterprise deployment
- **Real-time Processing** capabilities
- **Comprehensive Reporting** tools

---

**Repository**: https://github.com/chaotolabin/all-rating-companies  
**Maintainers**: Backend Team & Frontend Team