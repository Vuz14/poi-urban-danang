# Category Mapping: Google Maps -> Foody

Google Maps dùng taxonomy rất mịn (126 category trong tập POI clean), còn Foody trong tập test chỉ có 18 category. Vì vậy mapping nên là many-to-one: nhiều nhãn Google Maps được gom về một nhãn Foody/canonical category.

## Recommended Canonical Categories

| Canonical category | Foody target category | Google Maps categories / keywords | Mapping |
|---|---|---|---|
| Cafe/Dessert | Cafe/Dessert | Quán cà phê, cà phê espresso, quầy cà phê, phòng trà, trà trân châu, quầy giải khát, dessert | many-to-one |
| Restaurant | Nhà hàng | Nhà hàng, nhà hàng gia đình, nhà hàng Việt Nam, Hàn Quốc, Nhật Bản, Trung Quốc, Thái Lan, Ý, Pháp, Đức, Ấn Độ, Châu Âu, Châu Á | many-to-one |
| Casual Food | Quán ăn | Quán ăn nhỏ, quán ăn nhẹ, quán mì, phở, cơm, cháo, bữa sáng, bán mang về, ăn nhanh, sandwich | many-to-one |
| Street Food | Ăn vặt/vỉa hè | Gian hàng rong, cơ sở ăn uống lưu động, quán ăn nhẹ, khu ăn uống, món nướng, quầy tapa | many-to-one |
| Pub/Beer/Bar | Quán nhậu | Quán bia, quán rượu, quán nhậu, quán bar, bar cocktail, karaoke, beer garden, Bar & Grill | many-to-one |
| Seafood | Nhà hàng | Nhà hàng hải sản | many-to-one; giữ canonical Seafood nếu cần semantic label riêng |
| Bakery/Tiệm bánh | Tiệm bánh | Tiệm bánh, cửa hàng bánh, cửa hàng bánh ngọt, bánh cưới, xưởng bánh, bánh rán | many-to-one |
| Vegetarian | Ăn chay | Nhà hàng cho người ăn chay, món chay, nhà hàng ăn chay, thực phẩm hữu cơ | many-to-one |
| Fast Food | Quán ăn | Nhà hàng ăn nhanh, cửa hàng ăn nhanh, pizza, gà, cánh gà, bít tết, Udon, mì Trung Quốc | subtype của Casual Food |
| Grill/Hotpot | Nhà hàng / Quán nhậu | Món nướng, BBQ, Yakiniku, lẩu, heo sữa quay | intent-dependent |
| Store/Shop | Shop Online / Other | Store, cửa hàng, tạp phẩm, tiện lợi, siêu thị, trung tâm mua sắm | weak match; nên đưa Other nếu benchmark F&B |
| Accommodation/Leisure | Other | Nhà trọ, homestay, căn hộ nghỉ dưỡng, spa, vườn, sân chơi, khu cắm trại | weak match |
| Supplier/Manufacturer | Other | Nhà cung cấp F&B, nhà phân phối đồ uống, nhà sản xuất, xưởng bán buôn | weak match |
| Unknown/Other | Other | Category trống hoặc nhãn hiếm ngoài F&B | fallback |

## Foody Categories In Current Clean Test Set

| Foody raw category | Suggested canonical category |
|---|---|
| Quán ăn | Casual Food |
| Ăn vặt/vỉa hè | Street Food |
| Café/Dessert | Cafe/Dessert |
| Nhà hàng | Restaurant |
| Quán nhậu | Pub/Beer/Bar |
| Quán ăn, Quán nhậu | Pub/Beer/Bar or Casual Food, depending on query intent |
| Quán ăn, Giao cơm văn phòng | Casual Food |
| Tiệm bánh | Bakery/Tiệm bánh |
| Nhà hàng, Quán ăn | Restaurant |
| Ăn vặt/vỉa hè, Giao cơm văn phòng | Street Food |
| Ăn chay | Vegetarian |
| Shop Online | Store/Shop or Other |
| Nhà hàng, Du lịch sinh thái | Restaurant |
| Ăn vặt/vỉa hè, Quán ăn | Street Food |
| Beer club | Pub/Beer/Bar |
| Ăn vặt/vỉa hè, Café/Dessert | Cafe/Dessert or Street Food, depending on query intent |
| Buffet | Restaurant |
| Café/Dessert, Tiệm bánh | Cafe/Dessert or Bakery/Tiệm bánh, depending on query intent |

## Practical Rule For Retrieval

Use canonical category as a semantic guardrail:

1. If query has a strong intent keyword, e.g. "cafe", "cà phê", "trà sữa", only boost Cafe/Dessert and penalize Pub/Beer/Bar, Restaurant, Casual Food.
2. If query has "quán nhậu", "bia", "beer", boost Pub/Beer/Bar and penalize Cafe/Dessert.
3. If query has "hải sản", boost Seafood first, then Restaurant.
4. If query has no explicit category keyword, do not hard-filter; use cosine similarity plus a small category prior.

The machine-readable version is saved in `reports_data/category_mapping_google_to_foody.csv`.
