# Mifjpn Pocket 3D Eating & Sipping Anim — Bedrock Edition

![Bedrock](https://img.shields.io/badge/Bedrock_%26_Pocket-26.0%2B-0078D4?style=flat-square)
![Engine](https://img.shields.io/badge/min__engine__version-1.26.0-1f6feb?style=flat-square)
![Consumables](https://img.shields.io/badge/3_Stage_Bite_%26_Sip-42_Foods_%26_Drinks-ea580c?style=flat-square)
![Mobile](https://img.shields.io/badge/ARM_%2F_Pocket_60fps-Ultra_Low_VRAM_Molang-16a34a?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2ea043?style=flat-square)

Procedural **Pocket / ARM-Friendly 3-Stage Bite Disappearance, Tilting Liquid Drain & Humanoid Chewing Animation Pack (`Mifjpn-Good-Eat-Anim-Bedrock.mcpack`)** engineered from scratch for **Minecraft Bedrock & Pocket Edition 26.0+** (`min_engine_version: 1.26.0`, RenderDragon / Vibrant Visuals).

外部画像や第三者モデルを使用せず、スマートフォン・タブレット等の **Pocket（ARM モバイル環境）でもテクスチャ切り替え負荷ゼロで軽快に動作する Molang ボーン縮退方式の「3段階かじり減り（断面露出）」＆「器の傾き＋液面低下（飲み干し）」アニメーション（全42品目）** と、3人称・ペーパードール連動の咀嚼モーションを `NumPy` + `Pillow` から自動合成するパック（MITライセンス）です。

---

## Key Features / 技術仕様

* **Zero-Swap 3-Stage Bite Progression (`q.main_hand_item_use_duration` Molang)**
  * Solid foods (`apple`, `golden_apple`, `enchanted_golden_apple`, `bread`, meats, fish, `carrot`, `cookie`, `pumpkin_pie`, `melon_slice`, berries, potatoes, etc. — 35 items) progressively lose `bite_tip` at 32% eaten (exposing juicy inner flesh/crumb) and `bite_mid` at 66% eaten in a single draw call.
* **Tilting Bowl & Vessel Liquid Drain (7 Stews & Drinks)**
  * `mushroom_stew`, `rabbit_stew`, `beetroot_soup`, `suspicious_stew`, `honey_bottle`, `ominous_bottle`, and `milk_bucket` tilt smoothly toward the mouth (+46° to +64°) while the inner `liquid_fill` bone drains downward.
* **3rd-Person & Pocket Paper-Doll Chewing Kinetics (`animation.humanoid.use_item_progress`)**
  * Natural arm lift, rhythmic chewing oscillation, and subtle head nod without overriding `player.entity.json` (preserving full compatibility with server skins and capes).

---

## License

MIT License