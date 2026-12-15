!CHECK case: mirror_wired
!CHECK offload-only
!CHECK targets: cuda
!CHECK do: polyfc {polyfc_defaults} {polyfc_stdpar} -flto -o {output} {input}
!CHECK stderr-count: 0 no mirrorId
!CHECK stderr-count: 1 wired prelude/postlude
!CHECK do: {output}
!CHECK requires: pass

program test
    implicit none
    integer :: i
    integer, allocatable :: x(:)
    allocate(x(100))
    x = -1
    do concurrent (i = 1:100)
        x(i) = i
    end do
    if (all([ (i, i = 1, 100) ] == x)) then
        write(*, '(A)', advance = "no") "pass"
    else
        write(*, '(A)', advance = "no") "fail"
        stop 1
    end if
end program
