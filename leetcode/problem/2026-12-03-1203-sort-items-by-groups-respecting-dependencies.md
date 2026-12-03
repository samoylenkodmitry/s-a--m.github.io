---
layout: leetcode-entry
title: "1203. Sort Items by Groups Respecting Dependencies"
permalink: "/leetcode/problem/2026-12-03-1203-sort-items-by-groups-respecting-dependencies/"
leetcode_ui: true
entry_slug: "2026-12-03-1203-sort-items-by-groups-respecting-dependencies"
---

[1203. Sort Items by Groups Respecting Dependencies](https://leetcode.com/problems/sort-items-by-groups-respecting-dependencies/solutions/8633097/kotlin-rust-by-samoylenkodmitry-grlp/) hard
[substack](https://dmitriisamoilenko.substack.com/p/03122026-1203-sort-items-by-groups?r=2bam17&utm_campaign=post&utm_medium=web&showWelcomeOnShare=true)
[youtube](https://youtu.be/k_agL0jciYY)

https://dmitrysamoylenko.com/leetcode/

![03.12.2026.webp](/assets/leetcode_daily_images/03.12.2026.webp)
#### Join me on Telegram

https://t.me/leetcode_daily_unstoppable/1561

#### Problem TLDR

Sort by respecting items order and groups order

#### Intuition

```j
    //   46 minute - give up
```
Didn't solve.
Toposort: if groups equal make edge between items, if groups different make edge between groups. Then count incoming nodes count and remove 0-incoming nodes. The merge step is just groupBy items groups.
DFS solution: single adjucent list for nodes and groups, groups key with offset of items.size. If groups equal put edge between items otherwise between groups. Extra edge from group to its item. DFS with post order would be correct order.

#### Approach

* BFS will not work as it doesn't wait longest paths and make everything out of order

#### Complexity

- Time complexity:
$$O(n)$$

- Space complexity:
$$O(n)$$

#### Code

```kotlin
    fun sortItems(n: Int, m: Int, g: IntArray, b: List<List<Int>>) = run {
        var m = m; for (i in 0..<n) if (g[i] < 0) g[i] = m++
        val a = Array(n + m) { mutableListOf<Int>() }
        for (v in 0..<n) for (u in b[v])
            if (g[u] == g[v]) a[v] += u else a[n + g[v]] += n + g[u]
        for (i in 0..<n) a[n + g[i]] += i
        val v = IntArray(n + m); val o = mutableListOf<Int>()
        fun d(u: Int): Boolean = v[u] == 2 || v[u] == 0 && run {
            v[u] = 1; a[u].all(::d).also { v[u] = 2; if (u < n) o += u }
        }
        if ((n..<n + m).all(::d)) o else listOf()
    }
```
```rust
    pub fn sort_items(n: i32, m: i32, g: Vec<i32>, b: Vec<Vec<i32>>) -> Vec<i32> {
        let (n, mut m) = (n as usize, m as usize);
        let g: Vec<_> = g.into_iter().map(|x|
            if x < 0 { m += 1; m - 1 } else { x as usize }
        ).collect();
        let mut a = vec![vec![]; n + m];
        for (v, us) in b.iter().enumerate() { for &u in us {
            let u = u as usize;
            if g[u] == g[v] { a[v].push(u) } else { a[n + g[v]].push(n + g[u]) }
        }}
        for (i, &gi) in g.iter().enumerate() { a[n + gi].push(i) }
        fn d(u: usize, n: usize, a: &[Vec<usize>], v: &mut [u8], o: &mut Vec<i32>) -> bool {
            v[u] == 2 || v[u] == 0 && {
                v[u] = 1; let ok = a[u].iter().all(|&w| d(w, n, a, v, o));
                v[u] = 2; if u < n { o.push(u as i32) } ok
            }
        }
        let (mut v, mut o) = (vec![0; n + m], vec![]);
        if (n..n + m).all(|i| d(i, n, &a, &mut v, &mut o)) { o } else { vec![] }
    }
```

