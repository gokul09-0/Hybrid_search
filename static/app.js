document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const searchInput = document.getElementById('searchInput');
    const searchBtn = document.getElementById('searchBtn');
    const categoryFilter = document.getElementById('categoryFilter');
    const brandFilter = document.getElementById('brandFilter');
    const priceRange = document.getElementById('priceRange');
    const priceVal = document.getElementById('priceVal');
    const stockFilter = document.getElementById('stockFilter');
    const alphaRange = document.getElementById('alphaRange');
    const alphaVal = document.getElementById('alphaVal');
    const resetFiltersBtn = document.getElementById('resetFiltersBtn');
    const productGrid = document.getElementById('productGrid');
    const resultCountBadge = document.getElementById('resultCountBadge');
    const activeFiltersContainer = document.getElementById('activeFiltersContainer');
    const catalogCount = document.getElementById('catalogCount');

    // Event Listeners
    searchBtn.addEventListener('click', executeSearch);
    searchInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') executeSearch();
    });

    categoryFilter.addEventListener('change', executeSearch);
    brandFilter.addEventListener('change', executeSearch);
    stockFilter.addEventListener('change', executeSearch);

    priceRange.addEventListener('input', (e) => {
        priceVal.innerText = `$${Number(e.target.value).toLocaleString()}`;
    });
    priceRange.addEventListener('change', executeSearch);

    alphaRange.addEventListener('input', (e) => {
        const val = parseFloat(e.target.value);
        if (val === 0.0) alphaVal.innerText = "0.0 (Keyword Only)";
        else if (val === 1.0) alphaVal.innerText = "1.0 (Vector Only)";
        else alphaVal.innerText = `${val.toFixed(1)} (Hybrid)`;
    });
    alphaRange.addEventListener('change', executeSearch);

    resetFiltersBtn.addEventListener('click', () => {
        categoryFilter.value = "";
        brandFilter.value = "";
        priceRange.value = 4000;
        priceVal.innerText = "$4,000";
        stockFilter.checked = false;
        alphaRange.value = 0.5;
        alphaVal.innerText = "0.5 (Hybrid)";
        executeSearch();
    });

    // Preset chips
    document.querySelectorAll('.chip').forEach(chip => {
        chip.addEventListener('click', () => {
            searchInput.value = chip.dataset.q;
            if (chip.dataset.cat) {
                categoryFilter.value = chip.dataset.cat;
            }
            executeSearch();
        });
    });

    // Startup Init
    initSystem();
});

async function initSystem() {
    try {
        const res = await fetch('/api/status');
        const data = await res.json();

        document.getElementById('catalogCount').innerText = `Catalog: ${data.total_products} items`;

        // Populate Category Filter
        const catSelect = document.getElementById('categoryFilter');
        data.categories.forEach(cat => {
            const opt = document.createElement('option');
            opt.value = cat;
            opt.innerText = cat;
            catSelect.appendChild(opt);
        });

        // Populate Brand Filter
        const brandSelect = document.getElementById('brandFilter');
        data.brands.forEach(b => {
            const opt = document.createElement('option');
            opt.value = b;
            opt.innerText = b;
            brandSelect.appendChild(opt);
        });

        // Initial Search
        executeSearch();

    } catch (e) {
        console.error("Init failed:", e);
    }
}

async function executeSearch() {
    const query = document.getElementById('searchInput').value.trim();
    if (!query) return;

    const category = document.getElementById('categoryFilter').value || null;
    const brand = document.getElementById('brandFilter').value || null;
    const maxPrice = parseFloat(document.getElementById('priceRange').value) || null;
    const inStockOnly = document.getElementById('stockFilter').checked;
    const alpha = parseFloat(document.getElementById('alphaRange').value);

    const payload = {
        query: query,
        category: category,
        brand: brand,
        max_price: maxPrice < 4000 ? maxPrice : null,
        in_stock_only: inStockOnly,
        alpha: alpha,
        top_k: 12
    };

    try {
        const res = await fetch('/api/search', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        renderResults(data);
    } catch (e) {
        console.error("Search failed:", e);
    }
}

function renderResults(data) {
    const grid = document.getElementById('productGrid');
    const resultCountBadge = document.getElementById('resultCountBadge');
    const activeFiltersContainer = document.getElementById('activeFiltersContainer');

    grid.innerHTML = '';
    resultCountBadge.innerText = `${data.total_eligible} found`;

    // Active filters summary tags
    activeFiltersContainer.innerHTML = '';
    const filters = data.metadata_filters_applied || {};
    for (const [key, val] of Object.entries(filters)) {
        const tag = document.createElement('span');
        tag.className = 'filter-tag';
        tag.innerText = `${key}: ${val}`;
        activeFiltersContainer.appendChild(tag);
    }

    if (!data.results || data.results.length === 0) {
        grid.innerHTML = `<div style="grid-column: 1/-1; text-align: center; padding: 40px; color: #9ca3af;">No products found matching your metadata criteria.</div>`;
        return;
    }

    data.results.forEach(item => {
        const p = item.product;
        const card = document.createElement('div');
        card.className = 'product-card';
        card.innerHTML = `
            <div>
                <div class="product-brand">${escapeHtml(p.brand)} • ${escapeHtml(p.category)}</div>
                <div class="product-title">${escapeHtml(p.name)}</div>
                <div class="product-desc">${escapeHtml(p.description)}</div>
            </div>
            <div>
                <div class="product-meta">
                    <div class="product-price">$${p.price.toLocaleString()}</div>
                    <span class="stock-tag ${p.in_stock ? 'in-stock' : 'out-stock'}">
                        ${p.in_stock ? 'In Stock' : 'Out of Stock'}
                    </span>
                </div>
                <div class="rank-metrics">
                    <div class="rank-item">
                        <span>Hybrid RRF</span>
                        <strong>${item.hybrid_score}</strong>
                    </div>
                    <div class="rank-item">
                        <span>Vector Rank</span>
                        <strong>#${item.vector_rank}</strong>
                    </div>
                    <div class="rank-item">
                        <span>BM25 Score</span>
                        <strong>${item.keyword_bm25_score}</strong>
                    </div>
                </div>
            </div>
        `;
        grid.appendChild(card);
    });
}

function escapeHtml(text) {
    return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
