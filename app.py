import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from flask import Flask, render_template, request
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from werkzeug.utils import secure_filename
from mpl_toolkits.mplot3d import Axes3D 

app = Flask(__name__)

# --- KONFIGURASI ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_IMAGE_FOLDER = os.path.join(BASE_DIR, 'static', 'images')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
DEFAULT_DATASET = os.path.join(BASE_DIR, 'Country-data.csv') # Pastikan file ini ada

os.makedirs(STATIC_IMAGE_FOLDER, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['STATIC_IMAGE_FOLDER'] = STATIC_IMAGE_FOLDER
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def get_dataset_config(df):
    """
    Logika Kritis: Menentukan konfigurasi kolom berdasarkan dataset yang dikenali.
    Ini mencegah error saat visualisasi 3D atau 2D.
    """
    cols = df.columns.str.lower()
    
    # Deteksi Mall Customers
    if 'annual income (k$)' in cols or 'spending score (1-100)' in cols:
        return 'Mall Customers', 'Annual Income (k$)', 'Spending Score (1-100)', 'Age'
    
    # Deteksi Country Data
    elif 'gdpp' in cols and 'income' in cols:
        return 'Country Data', 'income', 'gdpp', 'health'
    
    # Deteksi Wholesale
    elif 'fresh' in cols and 'milk' in cols:
        return 'Wholesale Data', 'Grocery', 'Milk', 'Fresh'
    
    # Fallback untuk dataset asing (ambil kolom numerik dengan variansi tertinggi)
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 3:
            return 'Unknown Dataset', numeric_cols[0], numeric_cols[1], numeric_cols[2]
        elif len(numeric_cols) == 2:
            return 'Unknown Dataset', numeric_cols[0], numeric_cols[1], numeric_cols[0]
        else:
            return None, None, None, None

def preprocess_data(df):
    """
    Preprocessing data: Drop kolom ID, encode kategori, handle missing value.
    """
    df_clean = df.copy()
    
    # Drop kolom yang biasanya cuma ID (tidak berguna buat clustering)
    drop_candidates = ['CustomerID', 'id', 'ID', 'No', 'country', 'Country']
    for col in drop_candidates:
        if col in df_clean.columns:
            df_clean = df_clean.drop(columns=[col])
    
    # Encode kolom kategorikal (misal Gender di Mall Customer)
    le = LabelEncoder()
    for col in df_clean.columns:
        if df_clean[col].dtype == 'object':
            df_clean[col] = le.fit_transform(df_clean[col])
            
    # Isi missing value dengan mean (simple imputation)
    df_clean = df_clean.fillna(df_clean.mean())
    
    return df_clean

def generate_cluster_insights(df, cluster_col, features):
    insights = []
    means = df.groupby(cluster_col)[features].mean()
    global_means = df[features].mean()
    
    for i in range(len(means)):
        char_list = []
        for feat in features:
            cluster_val = means.loc[i, feat]
            global_val = global_means[feat]
            
            # Hitung persentase terhadap rata-rata global untuk presisi
            percent_diff = (cluster_val / global_val) * 100
            
            if percent_diff > 150: status = "Sangat Tinggi"
            elif percent_diff > 110: status = "Tinggi"
            elif percent_diff < 50: status = "Sangat Rendah (Kritis)" # Pembeda eksplisit
            elif percent_diff < 85: status = "Rendah"
            else: status = "Rata-rata"
            
            # Tambahkan nilai rata-rata aslinya agar user (kamu) bisa melihat angka pastinya
            char_list.append(f"{feat} {status} (avg: {cluster_val:.2f})")
        
        desc = ", ".join(char_list)
        insights.append(f"<strong>Cluster {i}:</strong> {desc}.")
        
    return "<br>".join(insights)

def process_clustering(filepath, k_value, filename_display):
    try:
        # 1. Baca Data
        df = pd.read_csv(filepath)
        
        # 2. Tentukan Konfigurasi Visualisasi
        dataset_name, col_x, col_y, col_z = get_dataset_config(df)
        
        if not col_x:
            return None, None, None, None, None, None, "Dataset tidak valid (kurang kolom numerik)."

        # 3. Preprocessing Data untuk Algoritma
        df_processed = preprocess_data(df)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_processed)

        # 4. Eksekusi K-Means
        kmeans = KMeans(n_clusters=k_value, init='k-means++', random_state=42)
        labels = kmeans.fit_predict(X_scaled)
        
        # Tempel hasil label ke dataframe asli
        df['Cluster'] = labels
        
        # Generate Insight Text
        insight_text = generate_cluster_insights(df, 'Cluster', [col_x, col_y, col_z])

        # --- VISUALISASI ---
        def setup_dark_plot(is_3d=False):
            plt.figure(figsize=(10, 6), facecolor='#111111')
            if is_3d:
                ax = plt.axes(projection='3d')
                ax.set_facecolor("#111111")
                ax.xaxis.set_pane_color((0.1, 0.1, 0.1, 1.0))
                ax.yaxis.set_pane_color((0.1, 0.1, 0.1, 1.0))
                ax.zaxis.set_pane_color((0.1, 0.1, 0.1, 1.0))
                # Set axis labels color
                ax.xaxis.label.set_color('white')
                ax.yaxis.label.set_color('white')
                ax.zaxis.label.set_color('white')
                ax.tick_params(axis='x', colors='#888888')
                ax.tick_params(axis='y', colors='#888888')
                ax.tick_params(axis='z', colors='#888888')
            else:
                ax = plt.axes()
                ax.set_facecolor("#111111")
                ax.tick_params(colors='#888888')
                ax.xaxis.label.set_color('white')
                ax.yaxis.label.set_color('white')
                for spine in ax.spines.values():
                    spine.set_color('#333333')
            return ax

        def save_and_close(fname):
            path = os.path.join(app.config['STATIC_IMAGE_FOLDER'], fname)
            plt.savefig(path, facecolor='#111111', edgecolor='none', bbox_inches='tight')
            plt.close()
            # Tambahkan query param random agar browser tidak cache gambar lama
            return os.path.join('static/images', fname).replace("\\", "/")

        # Plot 1: 2D Scatter
        ax = setup_dark_plot()
        sns.scatterplot(x=col_x, y=col_y, hue='Cluster', data=df, 
                        palette='bright', s=100, style='Cluster', ax=ax)
        plt.title(f'2D Segmentation: {col_x} vs {col_y}', color='white', fontweight='bold', pad=15)
        plt.grid(color='#333333', linestyle='--', linewidth=0.5, alpha=0.5)
        
        # Legend styling
        legend = plt.legend()
        plt.setp(legend.get_texts(), color='#cccccc')
        legend.get_frame().set_facecolor('#1a1a1a')
        legend.get_frame().set_edgecolor('#333333')
        
        scatter_url = save_and_close('plot_scatter.png')

        # Plot 2: 3D Scatter
        ax3d = setup_dark_plot(is_3d=True)
        colors = sns.color_palette("bright", k_value)
        for i in range(k_value):
            cluster_data = df[df['Cluster'] == i]
            ax3d.scatter(cluster_data[col_x], cluster_data[col_y], cluster_data[col_z], 
                         s=60, color=colors[i], label=f'Cluster {i}', alpha=0.9, edgecolors='white', linewidth=0.5)
        
        ax3d.set_title(f'3D Analysis (+ {col_z})', color='white', fontweight='bold', pad=20)
        ax3d.set_xlabel(col_x)
        ax3d.set_ylabel(col_y)
        ax3d.set_zlabel(col_z)
        ax3d.view_init(elev=25, azim=135)
        scatter3d_url = save_and_close('plot_scatter3d.png')

        # Plot 3: Boxplot (Outlier Check)
        ax_box = setup_dark_plot()
        # Melt data for visualization
        cols_to_plot = [col_x, col_y, col_z]
        df_melt = df.melt(id_vars='Cluster', value_vars=cols_to_plot, var_name='Metric', value_name='Value')
        
        sns.boxplot(x='Cluster', y='Value', hue='Metric', data=df_melt, palette='viridis', ax=ax_box)
        plt.yscale('log') # Log scale biar outlier terlihat jelas jika rentang data jauh
        plt.title('Feature Distribution per Cluster (Log Scale)', color='white', fontweight='bold', pad=15)
        plt.grid(axis='y', color='#333333', linestyle='--', alpha=0.5)
        
        legend = plt.legend()
        plt.setp(legend.get_texts(), color='#cccccc')
        legend.get_frame().set_facecolor('#1a1a1a')
        legend.get_frame().set_edgecolor('#333333')
        
        boxplot_url = save_and_close('plot_boxplot.png')

        # Plot 4: Elbow Method
        inertia = []
        range_k = range(1, 11)
        for i in range_k:
            km = KMeans(n_clusters=i, init='k-means++', random_state=42)
            km.fit(X_scaled)
            inertia.append(km.inertia_)
            
        ax_elb = setup_dark_plot()
        plt.plot(range_k, inertia, 'o-', color='#00FFA3', linewidth=2, markersize=8, markerfacecolor='white')
        plt.title('Elbow Method Evaluation', color='white', fontweight='bold', pad=15)
        plt.xlabel('Number of Clusters (k)', color='white')
        plt.ylabel('Inertia (SSE)', color='white')
        plt.grid(color='#333333', linestyle='--', alpha=0.5)
        elbow_url = save_and_close('plot_elbow.png')

        # Data Preview Table
        # Pindahkan kolom Cluster ke depan biar enak dilihat
        cols = ['Cluster'] + [c for c in df.columns if c != 'Cluster']
        df_sorted = df[cols].sort_values(by='Cluster')
        data_html = df_sorted.head(50).to_html(
            classes='table table-dark table-hover table-sm small align-middle', 
            index=False, 
            border=0,
            justify='center'
        )

        return elbow_url, scatter_url, scatter3d_url, boxplot_url, data_html, insight_text, None

    except Exception as e:
        print(f"ERROR: {str(e)}")
        return None, None, None, None, None, None, f"System Error: {str(e)}"

@app.route('/', methods=['GET', 'POST'])
def index():
    k = 3
    dataset_path = DEFAULT_DATASET
    filename_display = "Default: Country Data"
    error_msg = None
    
    # Cek apakah file default ada, kalau tidak buat dummy file biar gak crash
    if not os.path.exists(DEFAULT_DATASET):
        # Fallback logic if default csv missing
        pass 

    if request.method == 'POST':
        try: k = int(request.form.get('k_value', 3))
        except: k = 3
        
        uploaded_file = request.files.get('file_dataset')
        if uploaded_file and uploaded_file.filename != '':
            filename = secure_filename(uploaded_file.filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            uploaded_file.save(save_path)
            dataset_path = save_path
            filename_display = f"Uploaded: {filename}"
        else:
            # Jika user klik update tapi tidak upload file baru, pakai file terakhir yg diupload
            # Ini logic sederhana, idealnya pakai session.
             if os.path.exists(os.path.join(app.config['UPLOAD_FOLDER'], 'last_upload.csv')):
                 pass # Logic complex bisa ditambah disini, skrg kita stick to simple
    
    elbow, scatter, scatter3d, boxplot, data, insight, err = process_clustering(dataset_path, k, filename_display)
    
    if err: error_msg = err

    return render_template('index.html', 
                           elbow_url=elbow,
                           scatter_url=scatter,
                           scatter3d_url=scatter3d,
                           boxplot_url=boxplot,
                           data_preview=data,
                           insight_text=insight,
                           error_msg=error_msg,
                           current_k=k,
                           filename=filename_display)

if __name__ == '__main__':
    app.run(debug=True)