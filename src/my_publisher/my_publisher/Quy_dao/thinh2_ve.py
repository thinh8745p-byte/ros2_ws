def main():
    import argparse
    import os
    import sys
    import time

    import numpy as np

    # ===== 1. THAM SỐ =====
    ap = argparse.ArgumentParser()
    ap.add_argument('--goc', default=None)
    ap.add_argument('--ket-qua', default=None)
    ap.add_argument('--luu-anh', default=None)
    ap.add_argument('--chon', type=int, default=None)
    ap.add_argument('--chu-ky', type=float, default=0.5)
    ap.add_argument('--khong-phat', action='store_true', help='hien ca quy dao ngay, khong phat lai')
    argv = sys.argv[1:]
    if '--ros-args' in argv:
        argv = argv[:argv.index('--ros-args')]
    ARGS = ap.parse_args(argv)

    import matplotlib
    if ARGS.luu_anh:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import proj3d

    # ===== 2. IMPORT: đường dẫn 2 file CSV lấy từ thinh2.py (cùng file thinh2.py ghi) =====
    from my_publisher.thinh2 import FILE_GOC, FILE_KETQUA, JOINT_ROWS, doc_csv, fk_cac_khung, sai_so_tb

    # Cả 3 đồ thị dùng chung một bảng màu.
    # Mong muốn: xanh. TCP: cam. START: xanh lá. END: hồng.
    # Nét nhấc bút nhạt hơn nét hạ bút.
    XANH, HONG, XANH_LA = '#0050ff', '#d000aa', '#2ca02c'
    XANH_NHAT, CAM_DAM, CAM_NHAT = '#64b5f6', '#ef6c00', '#ffa726'

    # ===== 3. ĐỌC CSV =====
    def mang(rows, *cot):
        return np.array([[r[c] for c in cot] for r in rows], dtype=float)

    def tai_goc(ten):
        # ĐỌC thinh2_goc.csv.
        rows = doc_csv(ten)
        return {
            'n': len(rows), 'P': mang(rows, 'x_mm', 'y_mm', 'z_mm'),
            'q': mang(rows, 'q1_rad', 'q2_rad', 'q3_rad', 'q4_rad'),
            't': mang(rows, 't_s').ravel(),
            'but': mang(rows, 'but').ravel().astype(int),
            'net': mang(rows, 'net').ravel().astype(int),
            'chu': [r['chu'] for r in rows], 'loai': [r['loai'] for r in rows],
            'T_doan': mang(rows, 'T_doan_s').ravel() if rows and 'T_doan_s' in rows[0] else None,
            's': mang(rows, 's').ravel() if rows and 's' in rows[0] else None,
        }

    def tai_ket_qua(ten, n):
        # ĐỌC thinh2_ketqua.csv. Mỗi dòng đã ghi kèm lệnh đang gửi lúc nhận pose.
        if not os.path.exists(ten):
            return None
        try:
            rows = doc_csv(ten)
        except (OSError, ValueError, KeyError):
            return None
        kq = {'tcp': np.full((n, 3), np.nan), 'so_dong': 0,
              'stt': [], 't_lenh': [], 'tcp_ds': [], 'but': [], 'net': [], 'lenh': []}
        for r in rows:
            try:
                i = int(r['stt_lenh'])
                tcp = np.array([r['tcp_x_mm'], r['tcp_y_mm'], r['tcp_z_mm']], float)
                lenh = np.array([r['x_mm'], r['y_mm'], r['z_mm']], float)
                t_lenh = float(r['t_s'])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isnan(tcp).any():
                continue
            kq['so_dong'] += 1
            kq['stt'].append(i)
            kq['t_lenh'].append(t_lenh)
            kq['tcp_ds'].append(tcp)
            kq['but'].append(int(r.get('but', 0)))
            kq['net'].append(int(r.get('net', -1)))
            kq['lenh'].append(lenh)
            if 0 <= i < n:
                kq['tcp'][i] = tcp
        if kq['so_dong']:
            kq['stt'] = np.array(kq['stt'], int)
            kq['t_lenh'] = np.array(kq['t_lenh'], float)
            kq['but'] = np.array(kq['but'], int)
            kq['net'] = np.array(kq['net'], int)
            kq['tcp_ds'] = np.array(kq['tcp_ds'], float)
            kq['lenh'] = np.array(kq['lenh'], float)
        else:
            kq['stt'] = np.zeros(0, int)
            kq['t_lenh'] = np.zeros(0, float)
            kq['but'] = np.zeros(0, int)
            kq['net'] = np.zeros(0, int)
            kq['tcp_ds'] = np.zeros((0, 3))
            kq['lenh'] = np.zeros((0, 3))
        return kq

    # ===== 4. HÀM TIỆN ÍCH: nối điểm thành nét vẽ, tính cánh tay =====
    def duong_viet(P, but, net, hop_le):
        # Chỉ nối 2 điểm liên tiếp khi cả 2 hạ bút và cùng một nét. NaN để tách nét.
        out = []
        for i in range(len(P)):
            if not (hop_le[i] and but[i] == 1):
                continue
            noi = i > 0 and hop_le[i - 1] and but[i - 1] == 1 and net[i - 1] == net[i]
            if not noi and out:
                out.append([np.nan] * 3)
            out.append(P[i])
        return np.array(out) if out else np.full((1, 3), np.nan)

    def duong_nhac(P, but, hop_le):
        # Nối đoạn nhấc bút, kể cả điểm đặt bút ở hai đầu. Mỗi lần nhấc là một nét, tách bằng NaN.
        out = []
        i, n = 0, len(P)
        while i < n:
            if not (hop_le[i] and but[i] == 0):
                i += 1
                continue
            seg = []
            if i > 0 and hop_le[i - 1]:
                seg.append(P[i - 1])
            while i < n and hop_le[i] and but[i] == 0:
                seg.append(P[i])
                i += 1
            if i < n and hop_le[i] and but[i] == 1:
                seg.append(P[i])
            if len(seg) >= 2:
                if out:
                    out.append([np.nan] * 3)
                out.extend(seg)
        return np.array(out) if out else np.full((1, 3), np.nan)

    def khung(q):
        pts = np.array(fk_cac_khung(q)) * 1000.0
        return pts, pts[JOINT_ROWS]

    # ===== 5. DỰNG ĐỒ THỊ =====
    GOC = tai_goc(ARGS.goc or FILE_GOC)  # ĐỌC thinh2_goc.csv 1 lần: P = quỹ đạo mong muốn (nét xanh)
    N = GOC['n']
    P, Q, BUT, NET_DIEM, TS = GOC['P'], GOC['q'], GOC['but'], GOC['net'], GOC['t']
    T_DOAN, S_TIEN = GOC['T_doan'], GOC['s']
    # thinh2_ketqua.csv: đọc lại nhiều lần trong cap_nhat() (nét cam)
    KET_QUA_FILE = ARGS.ket_qua or FILE_KETQUA
    KQ = {'d': None, 'mtime': None}
    # Cùng cách chọn điểm với publish trong thinh2.py: giữ mẫu có t_s <= t.
    def mau_theo_t(t):
        if N <= 1 or t <= TS[0]:
            return 0
        i = int(np.searchsorted(TS, t, side='right') - 1)
        return min(max(i, 0), N - 1)

    # theo_file: bám t_s của lệnh robot đang gửi.
    # Phát lại file đã đủ: đồng hồ chạy đúng t_s, không tua.
    PHAT = {'i': N - 1, 'f': 0.0, 't': float(TS[-1]), 'xong': True, 'theo_file': False, 'da_thay': 0}
    DONG_HO = {'phat': None, 'cham': None}
    hop = np.ones(N, bool)
    dg = duong_viet(P, BUT, NET_DIEM, hop)
    nh = duong_nhac(P, BUT, hop)

    fig = plt.figure(figsize=(16.6, 11.4))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.15, 1.25, 0.92], height_ratios=[2.05, 0.95, 0.86],
                          left=0.05, right=0.985, top=0.93, bottom=0.045, hspace=0.46, wspace=0.12)
    ax3 = fig.add_subplot(gs[0, 0], projection='3d')
    ax_robot = fig.add_subplot(gs[0, 1], projection='3d', computed_zorder=False)
    ax_khop = fig.add_subplot(gs[0, 2])
    ax_info = fig.add_subplot(gs[2, :])
    ax_info.axis('off')

    # START/END = điểm đầu và điểm cuối cả quỹ đạo, kể cả đoạn nhấc bút.
    I_DAU, I_CUOI = 0, N - 1
    P_DAU, P_CUOI = P[I_DAU], P[I_CUOI]
    CANH0, KH0 = khung(Q[I_DAU])
    CANH1, KH1 = khung(Q[I_CUOI])

    def ve_canh_tay_3d(ax, q_pts, q_kh, mau, nhan):
        ax.plot(q_pts[:, 0], q_pts[:, 1], q_pts[:, 2], '-o', color=mau, lw=2.4, ms=5, label=nhan, zorder=2)
        for k in range(4):
            ax.text(q_kh[k, 0], q_kh[k, 1], q_kh[k, 2] + 4, 'J%d' % (k + 1), color=mau, fontsize=8)

    def ve_canh_tay_2d(q_pts, q_kh, mau, kieu, dau):
        ax_khop.plot(q_pts[:, 1], q_pts[:, 0], kieu, color=mau, lw=2.4)
        ax_khop.plot(q_kh[:, 1], q_kh[:, 0], 'o', color=mau, ms=7)
        ax_khop.plot(q_pts[-1, 1], q_pts[-1, 0], dau, color=mau, ms=11, mec='k')
        for k in range(4):
            ax_khop.annotate('J%d' % (k + 1), (q_kh[k, 1], q_kh[k, 0]), fontsize=8, color=mau,
                             xytext=(4, 4), textcoords='offset points')

    # ---------- 1) 3D phóng to: mong muốn xanh, TCP cam ----------
    ax3.plot(dg[:, 0], dg[:, 1], dg[:, 2], '-o', color=XANH, lw=3.0, ms=5, label='mong muon (but ha)')
    ax3.plot(nh[:, 0], nh[:, 1], nh[:, 2], '--', color=XANH_NHAT, lw=1.8, label='mong muon (nhac but)')
    l_do3, = ax3.plot([], [], [], '-', color=CAM_DAM, lw=1.6, label='TCP (but ha)')
    l_nhac_do3, = ax3.plot([], [], [], linestyle=(0, (1.2, 1.4)), color=CAM_NHAT, lw=1.5, label='TCP (nhac but)')
    ax3.plot(*P_DAU, '^', color=XANH_LA, ms=11, mec='k', label='START')
    ax3.plot(*P_CUOI, 's', color=HONG, ms=10, mec='k', label='END')
    ax3.text(P_DAU[0] + 7, P_DAU[1], P_DAU[2],
             'START\nX=%.1f\nY=%.1f\nZ=%.1f' % tuple(P_DAU),
             color=XANH_LA, fontsize=8, fontweight='bold')
    ax3.text(P_CUOI[0] - 9, P_CUOI[1], P_CUOI[2],
             'END\nX=%.1f\nY=%.1f\nZ=%.1f' % tuple(P_CUOI),
             color=HONG, fontsize=8, fontweight='bold')
    l_s3, = ax3.plot([], [], [], '^', color=CAM_DAM, ms=8, mec='k')
    l_e3, = ax3.plot([], [], [], 's', color=CAM_DAM, ms=8, mec='k')
    l_now3, = ax3.plot([], [], [], 'o', mfc='none', mec='k', ms=11, mew=1.5)
    l_but3, = ax3.plot([], [], [], 'o', color=CAM_DAM, ms=7)
    l_chon3, = ax3.plot([], [], [], 'o', mfc='none', mec=XANH, ms=13, mew=1.8)
    l_chon_do3, = ax3.plot([], [], [], 's', mfc='none', mec=CAM_DAM, ms=13, mew=1.8)
    # Giới hạn theo đầu bút, không lấy cả cánh tay, để chữ và vòng nhấc bút hiện to.
    ax3.set_xlim(P[:, 0].min() - 14, P[:, 0].max() + 12)
    ax3.set_ylim(P[:, 1].min() - 12, P[:, 1].max() + 12)
    ax3.set_zlim(0, max(24.0, P[:, 2].max() + 8))
    ax3.set_box_aspect((1.05, 2.3, 1.15))
    # Nhìn từ phía trước: chữ đọc trái sang phải, vòng nhấc bút nổi lên trên.
    ax3.view_init(elev=22, azim=172)
    ax3.set_xlabel('X (mm)')
    ax3.set_ylabel('Y (mm)')
    ax3.set_zlabel('Z (mm)')
    ax3.set_title('Quy dao 3D day du\nNet lien: di chuyen (but ha). Net dut: nhac but')
    ax3.legend(loc='upper left', fontsize=7.5, framealpha=0.92)

    # ---------- 2) 3D cũ: đầu bút + tư thế cánh tay lúc bắt đầu / kết thúc ----------
    ax_robot.plot(nh[:, 0], nh[:, 1], nh[:, 2], '--', color=XANH_NHAT, lw=1.3, label='duong nhac but', zorder=4)
    ax_robot.plot(dg[:, 0], dg[:, 1], dg[:, 2], '-', color=XANH, lw=3.4, label='quy dao mong muon', zorder=5)
    l_nhac_r, = ax_robot.plot([], [], [], '--', color=CAM_NHAT, lw=1.15, label='TCP nhac but', zorder=6)
    l_do_r, = ax_robot.plot([], [], [], '-', color=CAM_DAM, lw=1.7, label='TCP phan hoi', zorder=6)
    ve_canh_tay_3d(ax_robot, CANH0, KH0, XANH_LA, 'bat dau ve')
    ve_canh_tay_3d(ax_robot, CANH1, KH1, HONG, 'ket thuc ve')
    ax_robot.plot(*P_DAU, '^', color=XANH_LA, ms=12, mec='k')
    ax_robot.plot(*P_CUOI, 's', color=HONG, ms=11, mec='k')
    ax_robot.text(P_DAU[0] + 6, P_DAU[1] + 10, P_DAU[2] + 36,
                  'BAT DAU VE\nX=%.1f  Y=%.1f  Z=%.1f' % tuple(P_DAU),
                  color=XANH_LA, fontsize=8, fontweight='bold', zorder=7)
    ax_robot.text(P_CUOI[0] - 8, P_CUOI[1] - 12, P_CUOI[2] + 36,
                  'KET THUC VE\nX=%.1f  Y=%.1f  Z=%.1f' % tuple(P_CUOI),
                  color=HONG, fontsize=8, fontweight='bold', zorder=7)
    l_s_r, = ax_robot.plot([], [], [], '^', color=CAM_DAM, ms=8, mec='k')
    l_e_r, = ax_robot.plot([], [], [], 's', color=CAM_DAM, ms=8, mec='k')
    l_now_r, = ax_robot.plot([], [], [], '-', color='k', lw=1.2)
    l_but_r, = ax_robot.plot([], [], [], 'o', color=CAM_DAM, ms=7)
    l_chon_r, = ax_robot.plot([], [], [], 'o', mfc='none', mec=XANH, ms=12, mew=1.6)
    l_chon_do_r, = ax_robot.plot([], [], [], 's', mfc='none', mec=CAM_DAM, ms=12, mew=1.6)
    tat_ca = np.vstack([CANH0, CANH1, P])
    mn, mx = tat_ca.min(0) - 20, tat_ca.max(0) + 25
    ax_robot.set_xlim(mn[0], mx[0])
    ax_robot.set_ylim(mn[1], mx[1])
    ax_robot.set_zlim(0, mx[2])
    # Nhìn từ phía trước, hơi từ trên xuống: X bên trái, Z bên phải, chữ nằm ngang.
    # Cánh tay xanh bên trái, hồng bên phải; thanh trên nghiêng đúng góc đã xoay.
    ax_robot.set_box_aspect((1.05, 1.55, 0.85))
    ax_robot.view_init(elev=41, azim=-180)
    ax_robot.set_xlabel('X (mm)')
    ax_robot.set_ylabel('Y (mm)')
    ax_robot.set_zlabel('Z (mm)')
    ax_robot.set_title('Vi tri 3D cua dau but + tu the robot luc START/END')
    ax_robot.legend(loc='upper left', fontsize=7.5, framealpha=0.92)

    # ---------- 2D khớp: vẫn giữ tư thế START/END, quỹ đạo vẽ nhỏ để đối chiếu ----------
    ax_khop.plot(nh[:, 1], nh[:, 0], '--', color=XANH_NHAT, lw=1.15, zorder=1)
    ax_khop.plot(dg[:, 1], dg[:, 0], '-', color=XANH, lw=2.2, zorder=2)
    l_nhac_do2, = ax_khop.plot([], [], '--', color=CAM_NHAT, lw=1.0, zorder=2)
    l_do2, = ax_khop.plot([], [], '-', color=CAM_DAM, lw=1.6, zorder=3)
    l_s2, = ax_khop.plot([], [], '^', color=CAM_DAM, ms=7, mec='k', zorder=4)
    l_e2, = ax_khop.plot([], [], 's', color=CAM_DAM, ms=7, mec='k', zorder=4)
    ve_canh_tay_2d(CANH0, KH0, XANH_LA, '-', '^')
    ve_canh_tay_2d(CANH1, KH1, HONG, '-', 's')
    l_now2, = ax_khop.plot([], [], '-', color='k', lw=1.2)
    l_now2d, = ax_khop.plot([], [], 'o', color='k', ms=4)
    l_but2, = ax_khop.plot([], [], 'o', color=CAM_DAM, ms=6, zorder=6)
    l_chon2, = ax_khop.plot([], [], 'o', mfc='none', mec=XANH, ms=11, mew=1.5, zorder=5)
    l_chon_do2, = ax_khop.plot([], [], 's', mfc='none', mec=CAM_DAM, ms=11, mew=1.5, zorder=5)
    ax_khop.set_xlim(95, -95)
    ax_khop.set_ylim(-145, 145)
    ax_khop.set_aspect('equal', adjustable='box')
    ax_khop.set_xlabel('Y (mm)')
    ax_khop.set_ylabel('X (mm)')
    ax_khop.set_title('Khop robot luc START / END')
    ax_khop.grid(alpha=0.35)
    ax_khop.legend(handles=[
        plt.Line2D([0], [0], color=XANH_LA, marker='^', lw=2, label='START'),
        plt.Line2D([0], [0], color=HONG, marker='s', lw=2, label='END'),
        plt.Line2D([0], [0], color=XANH, lw=2, label='quy dao mong muon'),
        plt.Line2D([0], [0], color=XANH_NHAT, lw=1.2, ls='--', label='duong nhac but'),
        plt.Line2D([0], [0], color=CAM_DAM, lw=1.6, label='TCP phan hoi'),
    ], fontsize=7, loc='lower left')

    # ---------- 4 góc khớp trên một biểu đồ, theo thời gian quỹ đạo. ----------
    QD = np.degrees(Q)
    MAU_Q = ('#1565c0', '#2e7d32', '#e65100', '#6a1b9a')
    ax_goc = fig.add_subplot(gs[1, :])
    L_GOC, D_GOC = [], []
    for k, mau in enumerate(MAU_Q):
        ax_goc.plot(TS, QD[:, k], color=mau, lw=1.0, alpha=0.22)
        ln, = ax_goc.plot([], [], color=mau, lw=1.8, label='q%d' % (k + 1))
        mk, = ax_goc.plot([], [], 'o', color=mau, ms=5)
        L_GOC.append(ln)
        D_GOC.append(mk)
    lo, hi = float(QD.min()), float(QD.max())
    pad = max(1.0, 0.08 * (hi - lo))
    ax_goc.set_xlim(float(TS[0]) - 0.2, float(TS[-1]) + 0.2)
    ax_goc.set_ylim(lo - pad, hi + pad)
    moc, = ax_goc.plot([], [], color='k', lw=0.9, ls='--')
    Y_GOC = ax_goc.get_ylim()
    ax_goc.set_title('4 goc khop theo thoi gian')
    ax_goc.set_xlabel('t (s)')
    ax_goc.set_ylabel('Goc (do)')
    ax_goc.tick_params(labelsize=8)
    ax_goc.grid(alpha=0.35)
    ax_goc.legend(ncol=4, fontsize=8, loc='upper right')
    AX_GOC = [ax_goc]
    # Vùng xanh nhạt: đoạn quỹ đạo chứa điểm đang bấm.
    KHOANG = {'span': None, 't': None}

    t_info = ax_info.text(0.0, 1.0, '', va='top', family='monospace', fontsize=10, transform=ax_info.transAxes)
    t_tieude = fig.suptitle('Robot 2 ve chu THINH', fontsize=12)
    CHON = {'i': None}

    def tcp_robot(i):
        d = KQ['d']
        if d is None or i < 0 or np.isnan(d['tcp'][i]).any():
            return None
        return d['tcp'][i]

    def diem_tcp_cuoi(d):
        # Chỉ số dòng kết quả mới nhất. Chưa có dòng nào thì -1.
        if d is None:
            return -1
        idx = np.where(~np.isnan(d['tcp']).any(1))[0]
        return int(idx[-1]) if len(idx) else -1

    def bat_timer_cham():
        if DONG_HO['cham'] is not None:
            return
        timer = fig.canvas.new_timer(interval=int(ARGS.chu_ky * 1000))
        timer.add_callback(cap_nhat)
        timer.start()
        DONG_HO['cham'] = timer

    def khoang_doan(i):
        # [t đầu, t cuối] của đoạn chứa điểm i. Điểm nối có thể nằm ở đoạn bên cạnh.
        if T_DOAN is None:
            return None
        khoa = (int(NET_DIEM[i]), GOC['loai'][i])
        i0 = i
        while i0 > 0 and (int(NET_DIEM[i0 - 1]), GOC['loai'][i0 - 1]) == khoa:
            i0 -= 1
        if i0 > 0 and abs(S_TIEN[i0]) > 1e-6:
            t_dau = float(TS[i0 - 1])
        else:
            t_dau = float(TS[i0])
        return t_dau, t_dau + float(T_DOAN[i])

    def hien_khoang(i):
        doi = None if i is None else khoang_doan(i)
        if doi == KHOANG['t']:
            return
        if KHOANG['span'] is not None:
            KHOANG['span'].remove()
            KHOANG['span'] = None
        KHOANG['t'] = doi
        if doi is None:
            return
        KHOANG['span'] = ax_goc.axvspan(doi[0], doi[1], color='#90caf9', alpha=0.45, lw=0, zorder=0)

    def dong_moc(ten, i):
        # Một dòng START hoặc END: XYZ mong muốn, TCP nếu có, và sai số.
        p = P[i]
        s = '%s diem %d | t=%6.2f s | mong muon X=%7.2f Y=%7.2f Z=%6.2f' % (
            ten, i, TS[i], p[0], p[1], p[2])
        tcp = tcp_robot(i)
        if tcp is None:
            return s + ' | TCP chua co'
        sai = float(sai_so_tb(tcp, p))
        s += ' | TCP X=%7.2f Y=%7.2f Z=%6.2f | sai %6.3f mm' % (tcp[0], tcp[1], tcp[2], sai)
        return s

    def dong_tong_sai():
        d = KQ['d']
        if d is None or d['so_dong'] == 0:
            return 'Chua co TCP. Chay: ros2 run my_publisher thinh2 --ros'
        sai = sai_so_tb(d['tcp_ds'], d['lenh'])
        return 'Lech TCP so voi lenh dang gui, %d mau: TB %.3f mm, lon nhat %.3f mm' % (
            d['so_dong'], sai.mean(), sai.max())

    def mo_ta(i):
        hien_khoang(i)
        s = dong_moc('START', I_DAU) + '\n' + dong_moc('END  ', I_CUOI) + '\n' + dong_tong_sai()
        if i is None:
            s += '\nClick 1 diem de xem so thu tu, XYZ, sai so va goc da gui.'
            return s
        s += '\nDiem #%d / %d | %s | chu %s | %s' % (
            i, N - 1, 'but HA' if BUT[i] else 'nhac but', GOC['chu'][i], GOC['loai'][i])
        s += '\nMong muon (xanh): t = %7.3f s   X = %8.3f   Y = %8.3f   Z = %8.3f mm' % (
            TS[i], P[i, 0], P[i, 1], P[i, 2])
        tcp = tcp_robot(i)
        if tcp is None:
            s += '\nRobot tra ve (do): chua nhan duoc'
        else:
            sai = float(sai_so_tb(tcp, P[i]))
            s += '\nRobot tra ve (do): X = %8.3f   Y = %8.3f   Z = %8.3f mm | sai %6.3f mm' % (
                tcp[0], tcp[1], tcp[2], sai)
        qd = np.degrees(Q[i])
        s += '\nGoc da publish (do): q1=%7.2f  q2=%7.2f  q3=%7.2f  q4=%7.2f' % tuple(qd)
        return s

    def dat3(line, p):
        line.set_data_3d([] if p is None else [p[0]], [] if p is None else [p[1]], [] if p is None else [p[2]])

    def hien_moc_tcp(marker_zoom, marker_robot, marker_2d, p):
        dat3(marker_zoom, p)
        dat3(marker_robot, p)
        marker_2d.set_data([p[1]], [p[0]])

    def an_moc_tcp(marker_zoom, marker_robot, marker_2d):
        dat3(marker_zoom, None)
        dat3(marker_robot, None)
        marker_2d.set_data([], [])

    def hien_khung(i, q=None, p=None):
        if q is None:
            q = Q[i]
        if p is None:
            p = P[i]
        pts, kh = khung(q)
        l_now2.set_data(pts[:, 1], pts[:, 0])
        l_now2d.set_data(kh[:, 1], kh[:, 0])
        l_now_r.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        # Đồ thị phóng to chỉ chấm điểm đang xem, không vẽ cả cánh tay vào đó.
        l_now3.set_data_3d([p[0]], [p[1]], [p[2]])

    def chon(i, ve=True):
        CHON['i'] = i
        if i is None:
            l_chon2.set_data([], [])
            l_chon_do2.set_data([], [])
            dat3(l_chon3, None)
            dat3(l_chon_do3, None)
            dat3(l_chon_r, None)
            dat3(l_chon_do_r, None)
            l_now2.set_data([], [])
            l_now2d.set_data([], [])
            l_now3.set_data_3d([], [], [])
            l_now_r.set_data_3d([], [], [])
            t_info.set_text(mo_ta(None))
        else:
            l_chon2.set_data([P[i, 1]], [P[i, 0]])
            dat3(l_chon3, P[i])
            dat3(l_chon_r, P[i])
            tcp = tcp_robot(i)
            if tcp is None:
                l_chon_do2.set_data([], [])
                dat3(l_chon_do3, None)
                dat3(l_chon_do_r, None)
            else:
                l_chon_do2.set_data([tcp[1]], [tcp[0]])
                dat3(l_chon_do3, tcp)
                dat3(l_chon_do_r, tcp)
            hien_khung(i)
            t_info.set_text(mo_ta(i))
        if PHAT['xong']:
            ve_bieu_do_goc(N - 1, 0.0, N - 1 if i is None else i)
        if ve:
            fig.canvas.draw_idle()

    def ve_bieu_do_goc(den, f=0.0, con_tro=None):
        # Nét đậm: 4 góc đã đi tới thời điểm hiện tại. Nét đứng: thời điểm đang xem.
        if den is None or den < 0:
            for ln, mk in zip(L_GOC, D_GOC):
                ln.set_data([], [])
                mk.set_data([], [])
            moc.set_data([], [])
            return
        den = int(den)
        if f > 0 and den < N - 1:
            x_dau = (1.0 - f) * TS[den] + f * TS[den + 1]
            xs = np.append(TS[:den + 1], x_dau)
        else:
            x_dau = float(TS[den])
            xs = TS[:den + 1]
        if con_tro is None:
            i0, frac, x_now = den, (f if den < N - 1 else 0.0), x_dau
        else:
            i0 = int(np.clip(con_tro, 0, N - 1))
            frac, x_now = 0.0, float(TS[i0])
        i1 = min(i0 + 1, N - 1)
        for k in range(4):
            if f > 0 and den < N - 1:
                y_dau = (1.0 - f) * QD[den, k] + f * QD[den + 1, k]
                ys = np.append(QD[:den + 1, k], y_dau)
            else:
                ys = QD[:den + 1, k]
            y_now = (1.0 - frac) * QD[i0, k] + frac * QD[i1, k]
            L_GOC[k].set_data(xs, ys)
            D_GOC[k].set_data([x_now], [y_now])
        moc.set_data([x_now, x_now], list(Y_GOC))

    # ===== 6. CẬP NHẬT (timer gọi lại): ĐỌC thinh2_ketqua.csv, vẽ nét cam =====
    def cap_nhat(_=None):
        # chỉ đọc lại khi file vừa được ghi thêm (mtime đổi)
        if os.path.exists(KET_QUA_FILE):
            mt = os.path.getmtime(KET_QUA_FILE)
            if mt != KQ['mtime']:
                moi = tai_ket_qua(KET_QUA_FILE, N)
                if moi is not None:
                    KQ['d'] = moi
                KQ['mtime'] = mt
        d = KQ['d']
        cuoi = diem_tcp_cuoi(d)
        so = 0 if cuoi < 0 else cuoi + 1
        # thinh2.py mở lại file và ghi từ đầu: số dòng giảm, chuyển sang bám file.
        if so < PHAT['da_thay']:
            PHAT['theo_file'] = True
            PHAT['xong'] = False
            if DONG_HO['phat'] is not None:
                DONG_HO['phat'].stop()
            bat_timer_cham()
        PHAT['da_thay'] = so
        if PHAT['theo_file']:
            if d is not None and d['so_dong']:
                t_robot = float(d['t_lenh'][-1])
                i = mau_theo_t(t_robot)
            else:
                t_robot, i = 0.0, cuoi
            PHAT['t'] = t_robot
            PHAT['i'] = i
            PHAT['f'] = 0.0
            if i >= N - 1 and cuoi >= N - 1:
                PHAT['theo_file'] = False
                PHAT['xong'] = True
                dang_chay = False
            else:
                dang_chay = i >= 0
        else:
            i = PHAT['i']
            dang_chay = not PHAT['xong'] and 0 <= i < N
        dong = ''
        if d is not None and d['so_dong'] > 0:
            # TCP đã nhận của các lệnh có t_s <= thời điểm robot đang ở.
            if i >= 0 and len(d['t_lenh']):
                m = d['t_lenh'] <= PHAT['t'] + 1e-9
            else:
                m = np.zeros(d['so_dong'], bool)
            if m.any():
                Tm = d['tcp_ds'][m]
                hop = np.ones(int(m.sum()), bool)
                dd = duong_viet(Tm, d['but'][m], d['net'][m], hop)
                nn = duong_nhac(Tm, d['but'][m], hop)
            else:
                dd = nn = np.full((1, 3), np.nan)
            co = ~np.isnan(d['tcp']).any(1)
            l_do2.set_data(dd[:, 1], dd[:, 0])
            l_do3.set_data_3d(dd[:, 0], dd[:, 1], dd[:, 2])
            l_do_r.set_data_3d(dd[:, 0], dd[:, 1], dd[:, 2])
            l_nhac_do2.set_data(nn[:, 1], nn[:, 0])
            l_nhac_do3.set_data_3d(nn[:, 0], nn[:, 1], nn[:, 2])
            l_nhac_r.set_data_3d(nn[:, 0], nn[:, 1], nn[:, 2])
            # START/END của quỹ đạo TCP chỉ khi đúng điểm đầu và điểm cuối đã có số.
            if co[I_DAU]:
                hien_moc_tcp(l_s3, l_s_r, l_s2, d['tcp'][I_DAU])
            else:
                an_moc_tcp(l_s3, l_s_r, l_s2)
            if co[I_CUOI]:
                hien_moc_tcp(l_e3, l_e_r, l_e2, d['tcp'][I_CUOI])
            else:
                an_moc_tcp(l_e3, l_e_r, l_e2)
            dong = ' | TCP server: %d mau' % int(m.sum())
        else:
            l_do2.set_data([], [])
            l_do3.set_data_3d([], [], [])
            l_do_r.set_data_3d([], [], [])
            l_nhac_do2.set_data([], [])
            l_nhac_do3.set_data_3d([], [], [])
            l_nhac_r.set_data_3d([], [], [])
            an_moc_tcp(l_s3, l_s_r, l_s2)
            an_moc_tcp(l_e3, l_e_r, l_e2)
            dong = ''
        if PHAT['theo_file'] and i < 0:
            t_tieude.set_text('Cho thinh2.py ghi file ket qua (0/%d)' % N)
        elif dang_chay:
            but = 'but ha' if BUT[i] else 'nhac but'
            cach = 'Robot' if PHAT['theo_file'] else 'Quy dao'
            t_tieude.set_text('%s t=%6.2f s | diem %d/%d | %s | chu %s%s' % (
                cach, PHAT['t'], i, N - 1, but, GOC['chu'][i], dong))
        else:
            t_tieude.set_text('Robot 2 ve chu THINH' + dong)
        chon(CHON['i'], ve=False)
        if dang_chay:
            # Khi phát lại, f nằm giữa 2 điểm để nét nhảy dài không bị phóng hết trong 1 nhịp.
            f = 0.0 if PHAT['theo_file'] or i >= N - 1 else PHAT['f']
            if f > 0:
                p_now = (1 - f) * P[i] + f * P[i + 1]
                q_now = (1 - f) * Q[i] + f * Q[i + 1]
            else:
                p_now, q_now = P[i], Q[i]
            hien_khung(i, q_now, p_now)
            tcp = tcp_robot(i)
            if f > 0:
                tcp2 = tcp_robot(i + 1)
                if tcp is not None and tcp2 is not None:
                    tcp = (1 - f) * tcp + f * tcp2
            if tcp is None:
                l_but2.set_data([], [])
                dat3(l_but3, None)
                dat3(l_but_r, None)
            else:
                mau = CAM_DAM if BUT[i] else CAM_NHAT
                l_but2.set_data([tcp[1]], [tcp[0]])
                l_but2.set_color(mau)
                dat3(l_but3, tcp)
                l_but3.set_color(mau)
                dat3(l_but_r, tcp)
                l_but_r.set_color(mau)
            t_info.set_text(mo_ta(i))
            ve_bieu_do_goc(i, f)
        else:
            l_but2.set_data([], [])
            dat3(l_but3, None)
            dat3(l_but_r, None)
            if i < 0:
                ve_bieu_do_goc(-1)
            else:
                con_tro = CHON['i'] if CHON['i'] is not None else N - 1
                ve_bieu_do_goc(N - 1, 0.0, con_tro)
        fig.canvas.draw_idle()

    # ===== 7. CLICK CHUỘT: bấm vào 1 điểm để xem số thứ tự, XYZ, sai số, góc =====
    vt = {}

    def man_hinh_3d(ax, M):
        x2, y2, _ = proj3d.proj_transform(M[:, 0], M[:, 1], M[:, 2], ax.get_proj())
        return ax.transData.transform(np.column_stack([x2, y2]))

    def khi_nhan(ev):
        if ev.button == 1 and ev.inaxes in (ax_khop, ax_robot, ax3, *AX_GOC):
            vt['xy'] = (ev.x, ev.y)
            vt['ax'] = ev.inaxes

    def khi_tha(ev):
        if ev.button != 1 or 'xy' not in vt or ev.inaxes is not vt['ax']:
            return
        x0, y0 = vt.pop('xy')
        vt.pop('ax', None)
        if np.hypot(ev.x - x0, ev.y - y0) > 4:
            return
        if ev.inaxes in AX_GOC:
            if ev.xdata is None:
                return
            chon(int(np.argmin(np.abs(TS - ev.xdata))))
            return
        if ev.inaxes is ax_khop:
            xy = ax_khop.transData.transform(np.column_stack([P[:, 1], P[:, 0]]))
        else:
            xy = man_hinh_3d(ev.inaxes, P)
        k = int(np.argmin(np.hypot(xy[:, 0] - ev.x, xy[:, 1] - ev.y)))
        if np.hypot(xy[k, 0] - ev.x, xy[k, 1] - ev.y) <= 18:
            chon(k)

    # ===== 8. KHỞI ĐỘNG: --luu-anh | --khong-phat / bám theo file đang ghi | phát lại =====
    fig.canvas.mpl_connect('button_press_event', khi_nhan)
    fig.canvas.mpl_connect('button_release_event', khi_tha)
    chon(None, ve=False)
    if not ARGS.luu_anh and not ARGS.khong_phat:
        if os.path.exists(KET_QUA_FILE):
            KQ['d'] = tai_ket_qua(KET_QUA_FILE, N)
            KQ['mtime'] = os.path.getmtime(KET_QUA_FILE)
        cuoi = diem_tcp_cuoi(KQ['d'])
        PHAT['da_thay'] = 0 if cuoi < 0 else cuoi + 1
        # Chưa ghi đủ N điểm: không tua. Đi theo đúng dòng mới trong file kết quả.
        if cuoi < N - 1:
            PHAT['theo_file'] = True
            PHAT['i'] = cuoi
            PHAT['xong'] = False
        else:
            PHAT['i'] = 0
            PHAT['f'] = 0.0
            PHAT['t'] = float(TS[0])
            PHAT['xong'] = False
    cap_nhat()

    if ARGS.luu_anh:
        if ARGS.chon is not None:
            chon(ARGS.chon, ve=False)
        fig.savefig(ARGS.luu_anh, dpi=110)
        print('Da luu anh: %s' % ARGS.luu_anh)
    elif ARGS.khong_phat or PHAT['theo_file']:
        bat_timer_cham()
        plt.show()
    else:
        # Đồng hồ này chính là t trong thinh2.py khi publish lên server.
        T_HET = float(TS[-1])
        PHAT['t0'] = time.monotonic()

        def buoc_phat():
            if PHAT['theo_file']:
                return
            t = time.monotonic() - PHAT['t0']
            PHAT['t'] = t
            PHAT['f'] = 0.0
            if t >= T_HET:
                PHAT['i'] = N - 1
                PHAT['xong'] = True
                cap_nhat()
                timer_phat.stop()
                bat_timer_cham()
                return
            PHAT['i'] = mau_theo_t(t)
            cap_nhat()

        timer_phat = fig.canvas.new_timer(interval=50)
        timer_phat.add_callback(buoc_phat)
        DONG_HO['phat'] = timer_phat
        timer_phat.start()
        plt.show()


if __name__ == "__main__":
    main()