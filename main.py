import os


def max_matching(adj_lists, side, n):
    """Kuhn augmenting paths; 'side' is the smaller colour class."""
    match = [-1] * n
    seen = [0] * n
    stamp = 0

    def kuhn(u):
        for w in adj_lists[u]:
            if seen[w] == stamp:
                continue
            seen[w] = stamp
            mu = match[w]
            if mu < 0 or kuhn(mu):
                match[w] = u
                return True
        return False

    size = 0
    for u in side:
        stamp += 1
        if kuhn(u):
            size += 1
    return size


def mis_size(adj, comp):
    """Maximum independent set size of one component: max clique on the
    complement graph (Tomita-style colour-sort branch and bound)."""
    # local vertex list, ordered by complement degree descending
    verts = []
    m = comp
    while m:
        b = m & -m
        m ^= b
        verts.append(b.bit_length() - 1)
    n = len(verts)
    cdeg = []
    for u in verts:
        cdeg.append((n - 1 - (adj[u] & comp).bit_count(), u))
    cdeg.sort(reverse=True)
    verts = [t[1] for t in cdeg]
    # complement adjacency over local indices: bit j set iff verts[j] is
    # NOT adjacent to verts[i] and j != i
    lowmask = (1 << n) - 1
    pos = {u: i for i, u in enumerate(verts)}
    hadj = []
    for i, u in enumerate(verts):
        h = 0
        mm = adj[u] & comp
        while mm:
            b = mm & -mm
            mm ^= b
            h |= 1 << pos[b.bit_length() - 1]
        hadj.append(lowmask & ~h & ~(1 << i))

    # greedy clique lower bound
    best = 0
    cand = lowmask
    for i in sorted(range(n), key=lambda i: -hadj[i].bit_count()):
        b = 1 << i
        if cand & b:
            best += 1
            cand &= hadj[i]
            if not cand:
                break

    # greedy colouring of the complement graph as an upper bound
    def color_sort(P):
        order = []
        bounds = []
        color = 0
        p = P
        while p:
            color += 1
            avail = p
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                order.append(v)
                bounds.append(color)
                p &= ~b
                avail &= ~b
                avail &= ~hadj[v]
        return order, bounds

    def expand(rsize, P):
        nonlocal best
        order, bounds = color_sort(P)
        for i in range(len(order) - 1, -1, -1):
            if rsize + bounds[i] <= best:
                return
            v = order[i]
            newP = P & hadj[v]
            if newP:
                expand(rsize + 1, newP)
            elif rsize + 1 > best:
                best = rsize + 1
            P &= ~(1 << v)

    expand(0, lowmask)
    return best


def solve_graph(n, adj):
    total = 0
    seen = 0
    for v in range(n):
        if (seen >> v) & 1:
            continue
        b = 1 << v
        if adj[v] == 0:
            seen |= b
            continue
        comp = 0
        fr = b
        while fr:
            bb = fr & -fr
            fr ^= bb
            comp |= bb
            fr |= adj[bb.bit_length() - 1] & ~comp
        seen |= comp
        # colour the component while collecting its vertices
        color = {}
        verts = []
        side0 = []
        side1 = []
        color[v] = 0
        stack = [v]
        bip = True
        while stack and bip:
            u = stack.pop()
            cu = color[u]
            verts.append(u)
            (side1 if cu else side0).append(u)
            m2 = adj[u] & comp
            while m2:
                bb = m2 & -m2
                m2 ^= bb
                w = bb.bit_length() - 1
                cw = color.get(w)
                if cw is None:
                    color[w] = cu ^ 1
                    stack.append(w)
                elif cw == cu:
                    bip = False
                    break
        if bip:
            adj_lists = {}
            for u in verts:
                lst = []
                m2 = adj[u] & comp
                while m2:
                    bb = m2 & -m2
                    m2 ^= bb
                    lst.append(bb.bit_length() - 1)
                adj_lists[u] = lst
            side = side0 if len(side0) <= len(side1) else side1
            total += max_matching(adj_lists, side, n)
        else:
            total += comp.bit_count() - mis_size(adj, comp)
    return total


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outdir, exist_ok=True)
    try:
        names = sorted(os.listdir(indir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        with open(os.path.join(indir, name), "rb") as f:
            nums = f.read().split()
        idx = 0
        t = int(nums[idx])
        idx += 1
        out_lines = []
        for _ in range(t):
            n = int(nums[idx])
            m = int(nums[idx + 1])
            idx += 2
            adj = [0] * n
            end = idx + 2 * m
            while idx < end:
                u = int(nums[idx])
                v = int(nums[idx + 1])
                idx += 2
                adj[u] |= 1 << v
                adj[v] |= 1 << u
            out_lines.append(str(solve_graph(n, adj)))
        with open(os.path.join(outdir, name[:-3] + ".out"), "w") as f:
            f.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
